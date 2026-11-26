"""Execution-unit geometry for native component ownership (CPU metadata only).

An execution unit is the module whose forward fences one native execution slot:
its parameters are uploaded before the call and may be replaced after it. Two
streaming slots of the largest unit stay reserved inside the weight ceiling, so
unit size decides how much of a budget can hold resident weights.

The geometry is chosen from measured parameter sizes and module structure,
never from class or model names. There are two layouts:

``flat_list``
    Every parameter belongs to its outermost ``ModuleList`` item, or to its own
    module when no list encloses it. This fits flat stacks, such as the
    ``transformer_blocks`` of a DiT, where no single item dominates the
    component. It is the historical layout and is kept unchanged whenever no
    unit dominates.

``nested_list``
    A dominating unit that is mostly made of inner ``ModuleList`` items is
    replaced by those items, repeatedly, until no splittable unit dominates.
    This fits nested stacks, such as a UNet whose ``up_blocks`` items hold
    attention and resnet lists, which in turn hold transformer blocks. The
    parameters a split parent owns directly (the projections and norms it uses
    around its children) cannot stream with any one child, so they become
    component-lifetime resident state within a small bound.

The two layouts share the outermost-item rule; ``nested_list`` only refines
units the flat rule makes dominating. A component whose flat units all stay
within the dominance bound keeps its exact flat layout.
"""

from dataclasses import dataclass

FLAT_LIST = "flat_list"
NESTED_LIST = "nested_list"
# Bumped whenever unit assignment can change for an unchanged model, so that
# consumers that key measured budgets on unit geometry can tell layouts apart.
GEOMETRY_VERSION = 2  # 1: flat_list only; 2: adds nested_list

# A unit dominates the component above payload / DOMINANT_UNIT_DIVISOR.
DOMINANT_UNIT_DIVISOR = 16
# Split a dominating unit only when its inner list items hold at least this
# share of its bytes; small inner lists (such as an attention output list)
# leave the unit whole instead of turning most of it into resident state.
INNER_LIST_MIN_COVERAGE = 0.9
# All split-parent resident bytes together stay within payload / this divisor.
SPLIT_PARENT_RESIDENT_DIVISOR = 16


def _ancestors(path):
    parts = path.split(".") if path else []
    return [".".join(parts[:index]) for index in range(1, len(parts) + 1)]


def outermost_list_unit(path, list_items):
    """Flat rule: the outermost list item enclosing ``path``, else ``path`` itself."""
    return next((parent for parent in _ancestors(path) if parent in list_items), path)


def inner_list_unit(unit, path, list_items):
    """The outermost list item strictly inside ``unit`` that encloses ``path``, if any."""
    if not unit or not path.startswith(unit + "."):
        return None
    depth = len(unit.split("."))
    return next((parent for parent in _ancestors(path)[depth:] if parent in list_items), None)


@dataclass(frozen=True)
class UnitGeometry:
    """Detached assignment: owner path -> unit name, or ``None`` for split-parent residue."""

    kind: str
    unit_by_path: dict
    split_units: tuple
    split_parent_resident_bytes: int

    def snapshot(self):
        return {"execution_unit_geometry": self.kind, "split_units": len(self.split_units),
                "split_parent_resident_bytes": self.split_parent_resident_bytes}


def resolve_unit_geometry(owners, list_items, *, allow_nested=True):
    """Choose the flat or nested layout for parameter owners.

    ``owners`` holds ``(group_key, path, nbytes)`` per parameter owner, where
    ``path`` is the owning module path and ``group_key`` identifies one tensor
    group (aliases share it). ``list_items`` holds every ``ModuleList`` item
    path. Nothing here touches tensors, modules or CUDA.
    """
    group_bytes, group_paths = {}, {}
    for key, path, nbytes in owners:
        group_bytes[key] = nbytes
        group_paths.setdefault(key, set()).add(path)
    unit_by_path = {path: outermost_list_unit(path, list_items) for _, path, _ in owners}
    if not allow_nested or not group_bytes:
        return UnitGeometry(FLAT_LIST, unit_by_path, (), 0)
    total = sum(group_bytes.values())

    def unit_bytes(assignment):
        members = {}
        for key, paths in group_paths.items():
            for unit in {assignment[path] for path in paths} - {None}:
                members.setdefault(unit, set()).add(key)
        return {unit: sum(group_bytes[key] for key in keys) for unit, keys in members.items()}

    split, refused, resident = [], set(), 0
    while True:
        sizes = unit_bytes(unit_by_path)
        candidates = [unit for unit, size in sorted(sizes.items(), key=lambda item: -item[1])
                      if unit and unit not in refused and size * DOMINANT_UNIT_DIVISOR > total]
        if not candidates:
            break
        unit = candidates[0]
        refined = dict(unit_by_path)
        for path, current in unit_by_path.items():
            if current == unit:
                refined[path] = inner_list_unit(unit, path, list_items)
        # A group must stream with children or stay resident, never both.
        residue, covered, mixed = 0, 0, False
        for key, paths in group_paths.items():
            targets = {refined[path] for path in paths if unit_by_path[path] == unit}
            if not targets:
                continue
            if None in targets and (len(targets) > 1 or any(refined[path] is not None for path in paths)):
                mixed = True
                break
            if None in targets:
                residue += group_bytes[key]
            else:
                covered += group_bytes[key]
        children = {refined[path] for path in refined if unit_by_path[path] == unit} - {None}
        if (mixed or len(children) < 2 or covered < INNER_LIST_MIN_COVERAGE * sizes[unit]
                or (resident + residue) * SPLIT_PARENT_RESIDENT_DIVISOR > total):
            refused.add(unit)
            continue
        unit_by_path, resident = refined, resident + residue
        split.append(unit)
    if not split:
        return UnitGeometry(FLAT_LIST, unit_by_path, (), 0)
    return UnitGeometry(NESTED_LIST, unit_by_path, tuple(split), resident)
