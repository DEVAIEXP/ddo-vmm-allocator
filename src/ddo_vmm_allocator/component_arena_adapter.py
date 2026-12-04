"""Unified component ownership using the native fault/unit machinery.

No architecture names, parameter CPU cache or Python residency policy. Initial
scope: disjoint execution units, immutable file-backed parameters, bounded
device buffers and one compute stream.
Unit geometry (flat or nested lists) lives in ``execution_unit_geometry``.

Units inside module lists form the observed execution plan with GPU look-ahead,
with order learned on the first
pass when some unit is not a whole outermost list item (nested geometry).
"""

from dataclasses import dataclass, replace
import hashlib
import json
import re

from .model_arena_adapter import (
    ModelArenaError, ModelArenaAttachReport, ModelArenaModuleAdapter,
    ModelArenaWeightStore, NativeExecutionBuffer, NativeExecutionBuffers, _ModuleBinding,
    _ObservedExecutionQueue, _TensorBinding, _FileTensorDescriptor, _align_up, _list_item_path,
)
from .execution_unit_geometry import BLOCK_CHILD, FLAT_LIST, UnitGeometry, resolve_unit_geometry
from .tensor_owners import capture_model_tensor_owners


SMALL_AUXILIARY_POLICY_VERSION = 1
SMALL_AUXILIARY_THRESHOLD_BYTES = 16 * 1024
SMALL_AUXILIARY_LIMIT_BYTES = 64 * 1024**2


def inspect_component_layout(root, module_pattern=".*"):
    """Observe component ownership metadata without source reads or CUDA calls.

    This reports all parameter classes and aliases. Immutable descriptor and
    execution compatibility checks remain part of loaded-source discovery.
    """
    import torch

    if not isinstance(root, torch.nn.Module):
        raise TypeError("root must be a torch.nn.Module")
    pattern = re.compile(module_pattern)
    modules = dict(root.named_modules(remove_duplicate=False))
    matched = {name for name in modules if pattern.search(name)}
    groups, selected_modules, payload = [], set(), 0
    for group in capture_model_tensor_owners(root):
        if group.kind != "parameter":
            continue
        snapshot = group.snapshot()
        selected, unselected = [], []
        for name in snapshot["names"]:
            path = name.rpartition(".")[0]
            ancestors = [".".join(path.split(".")[:i]) for i in range(1, len(path.split(".")) + 1)]
            if pattern.search(path) or any(parent in matched for parent in ancestors):
                selected.append(name)
                selected_modules.add(path)
            else:
                unselected.append(name)
        if selected:
            payload = _align_up(payload, max(group.loader_tensor.element_size(), 256)) + group.nbytes
        groups.append({"names": list(snapshot["names"]), "selected_names": selected,
                       "nonselected_names": unselected, "shape": list(group.shape),
                       "dtype": str(group.dtype), "bytes": group.nbytes})
    buffers = [{"name": name, "shape": list(value.shape), "dtype": str(value.dtype),
                "bytes": value.numel() * value.element_size()} for name, value in root.named_buffers()]
    return {"schema_version": 2, "observation": "metadata_only", "module_pattern": module_pattern,
            "selected_module_count": len(selected_modules),
            "selected_modules": [{"name": name, "class": type(modules[name]).__name__}
                                 for name in modules if name in selected_modules],
            "selected_aligned_payload_bytes": payload,
            "unique_parameter_bytes": sum(g["bytes"] for g in groups),
            "selected_unique_parameter_bytes": sum(g["bytes"] for g in groups if g["selected_names"]),
            "nonselected_unique_parameter_bytes": sum(g["bytes"] for g in groups if g["nonselected_names"]),
            "shared_selected_nonselected_bytes": sum(g["bytes"] for g in groups
                                                     if g["selected_names"] and g["nonselected_names"]),
            "parameters": groups, "buffers": buffers,
            "unique_buffer_bytes": sum(value["bytes"] for value in buffers)}


@dataclass
class ComponentLayout:
    groups: tuple
    parameters: tuple  # group, offset, descriptor
    units: tuple  # name, module, parameter group indexes
    payload_bytes: int
    buffer_bytes: int
    component_lifetime_parameters: tuple = ()  # group, immutable descriptor
    geometry: UnitGeometry = UnitGeometry(FLAT_LIST, {}, (), 0)
    root: object = None  # the module whose call delimits one execution pass
    resident_selection: dict | None = None

    def planned_unit_names(self):
        """Units of the observed execution plan: those inside module lists."""
        return [name for name, _, _ in self.units if _list_item_path(name) is not None]

    def snapshot(self):
        result = {"schema_version": 1, "parameter_groups": len(self.parameters),
                "buffer_groups": sum(group.kind == "buffer" for group in self.groups),
                "payload_bytes": self.payload_bytes, "buffer_bytes": self.buffer_bytes,
                "execution_units": len(self.units), "lookahead": bool(self.planned_unit_names()),
                **self.geometry.snapshot()}
        if self.component_lifetime_parameters:
            result.update(component_lifetime_parameter_groups=len(self.component_lifetime_parameters),
                          component_lifetime_parameter_bytes=sum(g.nbytes for g, _ in self.component_lifetime_parameters))
        if self.resident_selection is not None:
            result["resident_selection"] = self.resident_selection
        return result

    def capacity_snapshot(self):
        """Detached loaded-source geometry; no native allocation/admission."""
        units = []
        for name, _, indices in self.units:
            payload = 0
            for index in indices:
                payload = _align_up(payload, 512) + self.parameters[index][0].nbytes
            units.append({"name": name, "parameter_groups": len(indices),
                          "execution_slot_payload_bytes": payload})
        largest = max(unit["execution_slot_payload_bytes"] for unit in units)
        return {**self.snapshot(), "observation": "loaded_source_preflight",
                "native_admission_validated": False,
                "unique_parameter_bytes": (sum(group.nbytes for group, _, _ in self.parameters)
                                           + sum(g.nbytes for g, _ in self.component_lifetime_parameters)),
                "execution_slot_count": 2, "execution_slot_payload_bytes": largest,
                "execution_slot_total_payload_bytes": 2 * largest,
                "units": units}


def discover_component_layout(root, file_slices, *, buffer_limit_bytes, _prepared_groups=None,
                              _component_lifetime_root_limit_bytes=None, nested_units=True, unit_level=None,
                              module_pattern=".*", auto_resident_auxiliaries=False):
    """Preflight before any allocator operation or module mutation.

    ``nested_units`` permits the structural ``nested_list`` geometry; with it
    off, or when no unit dominates, the ``flat_list`` layout is used, refined
    into ``block_child`` units when ``unit_level`` (default: the configured
    execution-unit level) is ``"block_child"``.
    """
    if unit_level is None:
        unit_level = "block"
    if unit_level not in ("block", "block_child"):
        raise ValueError(f"unsupported execution unit level {unit_level!r}")
    if type(buffer_limit_bytes) is not int or buffer_limit_bytes < 0:
        raise ValueError("component buffer limit must be a non-negative byte integer")
    if (_component_lifetime_root_limit_bytes is not None
            and (type(_component_lifetime_root_limit_bytes) is not int
                 or _component_lifetime_root_limit_bytes < 0)):
        raise ValueError("component-lifetime root limit must be a non-negative byte integer")
    groups = capture_model_tensor_owners(root) if _prepared_groups is None else _prepared_groups
    if (_component_lifetime_root_limit_bytes is None
            and any(group.kind == "parameter" and any(owner is root for owner, _, _ in group.owners)
                    for group in groups)
            and any(group.kind == "parameter" and any(owner is not root for owner, _, _ in group.owners)
                    for group in groups)):
        # Root state is consumed around descendant calls, not in a swappable
        # execution slot. Reuse the bounded lifetime buffer and its budget charge.
        _component_lifetime_root_limit_bytes = buffer_limit_bytes
    modules = dict(root.named_modules())
    pattern = re.compile(module_pattern)
    list_items = {}
    import torch

    if any(module.training for module in modules.values()):
        raise ValueError("component ownership requires eval mode for immutable inference")
    for path, module in modules.items():
        if isinstance(module, (torch.nn.Embedding, torch.nn.EmbeddingBag)) and module.max_norm is not None:
            raise ValueError("in-place embedding renormalization is incompatible with immutable native sources")
        if isinstance(module, torch.nn.ModuleList):
            for index, child in enumerate(module):
                list_items[f"{path}.{index}" if path else str(index)] = child
    if module_pattern != ".*":
        # The pattern defines execution boundaries, never partial ownership.
        # Parameters outside these boundaries remain owned by their consumers.
        matched = {path: module for path, module in modules.items()
                   if path and pattern.search(path)}
        if not matched:
            raise ValueError(f"no component execution modules matched {module_pattern!r}")
        list_items = matched
    candidates, buffers = [], 0
    lifetime, lifetime_bytes = [], 0
    for group in groups:
        source = group.loader_tensor
        if source.device.type != "cpu" or not source.is_contiguous() or not source.numel():
            raise ValueError("component ownership requires materialized contiguous nonempty CPU tensors")
        if group.kind == "buffer":
            buffers += group.nbytes
            continue
        descriptor = file_slices.lookup(source) if file_slices is not None else None
        if descriptor is None:
            raise ValueError(f"component parameter has no immutable file source: {group.snapshot()['names']}")
        if _component_lifetime_root_limit_bytes is not None and any(owner is root for owner, _, _ in group.owners):
            if not all(owner is root for owner, _, _ in group.owners) or type(source) is not torch.nn.Parameter:
                raise ValueError("component-lifetime root state requires plain parameters with root-only owners")
            lifetime.append((group, descriptor))
            lifetime_bytes += group.nbytes
            continue
        candidates.append((group, descriptor))

    def owner_path(names):
        return names[0].rsplit(".", 1)[0] if "." in names[0] else ""

    geometry = resolve_unit_geometry(
        [(index, owner_path(names), group.nbytes)
         for index, (group, _) in enumerate(candidates) for _, _, names in group.owners],
        list_items, allow_nested=nested_units, block_child=unit_level == "block_child")
    # Resolve hierarchy with the complete payload first. Optional small-state
    # selection must not change nested-parent lifetimes or unit splitting.
    selected = set()
    selection = None
    if auto_resident_auxiliaries:
        selected, selection = _select_small_auxiliaries(candidates, geometry, owner_path, lifetime)
    split_items = set(geometry.split_units) if geometry.kind == BLOCK_CHILD else set()
    parameters, units, offset = [], {}, 0
    for group, descriptor in candidates:
        if (id(group) in selected
                or all(geometry.unit_by_path[owner_path(names)] is None for _, _, names in group.owners)):
            # Split-parent state is consumed around its children: keep it resident.
            if type(group.loader_tensor) is not torch.nn.Parameter:
                raise ValueError("split-parent resident state requires plain parameters")
            lifetime.append((group, descriptor))
            continue
        source = group.loader_tensor
        offset = _align_up(offset, max(source.element_size(), 256))
        position = len(parameters)
        parameters.append((group, offset, descriptor))
        offset += group.nbytes
        for owner, key, names in group.owners:
            unit = geometry.unit_by_path[owner_path(names)]
            if unit in list_items:
                unit_module = list_items[unit]
            elif unit.rpartition(".")[0] in split_items:
                unit_module = modules[unit]  # a direct child of a split block
            else:
                unit_module = getattr(owner, "_ddo_execution_module", owner)
            entry = units.setdefault(unit, [unit_module, []])
            if position not in entry[1]:
                entry[1].append(position)
    if not parameters:
        raise ValueError("component has no file-backed parameters")
    if buffers > buffer_limit_bytes:
        raise ValueError("component buffers exceed the explicit device-buffer limit")
    if (_component_lifetime_root_limit_bytes is not None
            and buffers + lifetime_bytes > _component_lifetime_root_limit_bytes):
        raise ValueError("component-lifetime root state and buffers exceed the explicit component limit")
    names = list(units)
    if "" in units and len(units) > 1:
        raise ValueError("overlapping direct-parameter execution units are not supported")
    # A parameter-owning parent consumes its parameter across child calls.
    # Enclose descendant units in that parent rather than swapping native
    # storage underneath an active invocation. This is execution geometry,
    # not an architecture-specific residency or cache policy.
    merged = {}
    for name, (unit_module, indices) in units.items():
        ancestors = [parent for parent in names if parent and name.startswith(parent + ".")]
        enclosing = min(ancestors, key=lambda path: len(path.split("."))) if ancestors else name
        entry = merged.setdefault(enclosing, [units[enclosing][0], []])
        for index in indices:
            if index not in entry[1]:
                entry[1].append(index)
    units = merged
    return ComponentLayout(groups, tuple(parameters),
                           tuple((name, module, tuple(indices)) for name, (module, indices) in units.items()),
                           offset, buffers, tuple(lifetime), geometry, root, selection)


def _select_small_auxiliaries(candidates, geometry, owner_path, mandatory):
    """Bounded static lifetime classification, not a second weight cache.

    Plain biases and small non-matrix state can share the existing native
    lifetime backing. Matrix/kernel weights and tensor subclasses retain their
    execution-unit route. Shared Parameter groups are selected atomically.
    """
    import torch

    def streamed(group):
        return any(geometry.unit_by_path[owner_path(names)] is not None for _, _, names in group.owners)

    def eligible(group):
        return (type(group.loader_tensor) is torch.nn.Parameter
                and group.nbytes <= SMALL_AUXILIARY_THRESHOLD_BYTES
                and all(key != "weight" or owner._parameters[key].ndim < 2
                        for owner, key, _ in group.owners))

    mandatory_groups = [group for group, _ in mandatory] + [
        group for group, _ in candidates if not streamed(group)]
    # Count the same 512-byte packing as NativeExecutionBuffer, including
    # mandatory root and split-parent state, before admitting optional state.
    packed = 0
    for group in mandatory_groups:
        packed = _align_up(packed, 512) + group.nbytes
    packed = _align_up(packed, 512)
    eligible_groups = [group for group, _ in candidates if streamed(group) and eligible(group)]
    selected, records = set(), []
    for group in sorted(eligible_groups, key=lambda g: (g.nbytes, tuple(g.snapshot()["names"]))):
        required = _align_up(group.nbytes, 512)
        if packed + required > SMALL_AUXILIARY_LIMIT_BYTES:
            continue
        packed += required
        selected.add(id(group))
        records.append({"names": sorted(group.snapshot()["names"]), "bytes": group.nbytes})
    records.sort(key=lambda record: record["names"])
    if not any(streamed(group) and id(group) not in selected for group, _ in candidates):
        # A standalone scalar-only component still needs an execution boundary.
        selected.clear()
        records.clear()
    digest = hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return selected, {"policy_version": SMALL_AUXILIARY_POLICY_VERSION,
                      "threshold_bytes": SMALL_AUXILIARY_THRESHOLD_BYTES,
                      "limit_bytes": SMALL_AUXILIARY_LIMIT_BYTES,
                      "eligible_groups": len(eligible_groups), "selected_groups": len(records),
                      "selected_bytes": sum(record["bytes"] for record in records),
                      "selection_sha256": digest, "parameters": records}


class ComponentArenaAdapter(ModelArenaModuleAdapter):
    def __init__(self, store):
        super().__init__(store)
        self._ownership_groups = ()
        self._retirement_event = None
        self._component_lifetime_buffer = None
        self.component_report = {}

    def _move_buffer(self, source):
        return source.to(f"cuda:{self.store._device_ordinal}")

    def _native_view(self, group, source, offset):
        stable, signature = self.store.stable_tensor(offset=offset, source=source)
        if stable.device.type != "cuda":
            raise ModelArenaError("component publication requires a CUDA native view, not a retained CPU source")
        return stable, signature

    def _completion_event(self):
        import torch

        event = torch.cuda.Event(enable_timing=False)
        event.record(torch.cuda.current_stream(self.store._device_ordinal))
        return event

    def _make_component_lifetime_buffer(self, size):
        return NativeExecutionBuffer(self.store, size)

    def _publish_component_lifetime_parameters(self, parameters):
        """Upload state that stays resident for the whole component lifetime.

        Root state (FP8 route) and split-parent state (``nested_list``
        geometry) share one native buffer charged against the weight ceiling.
        """
        if not parameters:
            return
        size = 0
        bindings = []
        for group, descriptor in parameters:
            source = group.loader_tensor
            owner, key, names = group.owners[0]
            metadata = _FileTensorDescriptor(group.shape, group.dtype, group.nbytes, source.element_size())
            bindings.append(_TensorBinding(owner, key, metadata, descriptor, None, 0,
                                           group.nbytes, label=names[0]))
            size = _align_up(size, 512) + group.nbytes
            del source
        self._component_lifetime_buffer = self._make_component_lifetime_buffer(size)
        self.store._component_lifetime_buffer = self._component_lifetime_buffer
        views, ready = self._component_lifetime_buffer.upload(bindings)
        self.store.wait_for_compute(ready)
        for (group, _), (_, view) in zip(parameters, views, strict=True):
            group.publish(view)
            self.store._source_stats["file_backed_bindings"] += 1
            self.store._source_stats["file_backed_bytes"] += group.nbytes
        self.component_report.update(
            component_lifetime_native_capacity_bytes=self._component_lifetime_buffer.capacity_bytes,
            component_lifetime_uploads=1)

    def _fence_component_lifetime(self):
        import torch

        self._component_lifetime_buffer.finish_compute(torch.cuda.current_stream(self.store._device_ordinal))

    def attach_component(self, layout):
        self._ownership_groups = layout.groups
        self.component_report = layout.snapshot()
        bindings = []
        spans = tuple((offset, group.nbytes) for group, offset, _ in layout.parameters)
        with self.store.view_setup(spans):
            for group, offset, descriptor in layout.parameters:
                source = group.loader_tensor
                stable, signature = self._native_view(group, source, offset)
                metadata = _FileTensorDescriptor(group.shape, group.dtype, group.nbytes, source.element_size())
                group.publish(stable)
                owner, key, names = group.owners[0]
                binding = _TensorBinding(owner, key, metadata, descriptor, stable, offset,
                                         group.nbytes, signature=signature, label=names[0])
                bindings.append(binding)
                self._address_bindings[stable.data_ptr()] = binding
                self.store._source_stats["file_backed_bindings"] += 1
                self.store._source_stats["file_backed_bytes"] += group.nbytes
                del source
        for group in layout.groups:
            if group.kind == "buffer":
                group.publish(self._move_buffer(group.loader_tensor))
        self._publish_component_lifetime_parameters(layout.component_lifetime_parameters)
        for name, module, indices in layout.units:
            state = _ModuleBinding(name, module, [bindings[index] for index in indices], {},
                                   guard_reentry=True)
            self._bindings.append(state)
            self._execution_units.append(state)
        planned = set(layout.planned_unit_names())
        if planned:
            states = [unit for unit in self._execution_units if unit.module_name in planned]
            for unit in states:
                unit.planned = True
            learn = any(_list_item_path(unit.module_name) != unit.module_name for unit in states)
            self._execution_queue = _ObservedExecutionQueue(states, learn=learn)
            if layout.root is not None:
                self._register_execution_pass(layout.root)
        # Geometry only: native slots/admission retain the existing GPU ceiling.
        if self.store._streaming_enabled and self.store._native_shard_transport is not None:
            maximum = 0
            for unit in self._execution_units:
                size = 0
                for binding in unit.tensors:
                    size = _align_up(size, 512) + binding.nbytes
                maximum = max(maximum, size)
            self.store.execution_buffer = NativeExecutionBuffers(self.store, maximum)
        for unit in self._execution_units:
            self._register_execution_unit(unit)
        self.store._native_shard_transport.prepare_sources(self._execution_units)
        return ModelArenaAttachReport("component_parameters", len(layout.units), len(bindings),
                                      len(layout.units), layout.payload_bytes,
                                      self.store.virtual_bytes, self.store.page_bytes, self)

    def close(self):
        if any(unit.active for unit in self._execution_units):
            raise ModelArenaError("cannot close a component with an active execution unit")
        if self._component_lifetime_buffer is not None:
            self._fence_component_lifetime()
        super().close()  # Last upload/compute users and pins must retire first.
        published = [group for group in self._ownership_groups if group.state in ("published", "retiring")]
        if published:
            if self._retirement_event is None:
                self._retirement_event = self._completion_event()
            self._retirement_event.synchronize()
            for group in published:
                if not group.retire(self._retirement_event):
                    raise ModelArenaError("component final-consumer completion is unproven")
        for group in self._ownership_groups:
            if group.state == "publication_failed":
                group.rollback_failed_publication()
        self._ownership_groups = ()
        self._retirement_event = None
        if self._component_lifetime_buffer is not None:
            self._component_lifetime_buffer.close()
            self._component_lifetime_buffer = None
            self.store._component_lifetime_buffer = None


def _component_lifetime_store_kwargs(layout, library, store_kwargs):
    """Charge page-rounded persistent backing against the existing ceiling."""
    if not layout.component_lifetime_parameters:
        return dict(store_kwargs), 0
    size = 0
    for group, _ in layout.component_lifetime_parameters:
        size = _align_up(size, 512) + group.nbytes
    granularity = library.device_granularity(store_kwargs.get("device_ordinal", 0))
    requested_page = store_kwargs.get("page_size_bytes", 0)
    if (type(granularity) is not int or granularity <= 0 or type(requested_page) is not int
            or requested_page < 0):
        raise ValueError("component-lifetime state requires a valid native page size")
    page = _align_up(requested_page or granularity, granularity)
    charge = _align_up(size, page)
    ceiling = store_kwargs.get("resident_budget_bytes")
    if type(ceiling) is not int or ceiling <= charge:
        raise ValueError("component-lifetime state exceeds the existing weight ceiling")
    return {**store_kwargs, "resident_budget_bytes": ceiling - charge}, charge


def _record_component_lifetime_charge(adapter, layout, report, charge, declared, adjusted):
    if not charge:
        return report
    if adapter._component_lifetime_buffer.capacity_bytes != charge:
        raise ModelArenaError("component-lifetime capacity differs from its reserved budget charge")
    adapter.component_report.update(component_lifetime_budget_charge_bytes=charge,
                                    declared_total_weight_ceiling_bytes=declared,
                                    arena_weight_ceiling_bytes=adjusted)
    return replace(report, attached_tensors=report.attached_tensors + len(layout.component_lifetime_parameters))


def attach_component_parameters(root, library, *, component_buffer_limit_bytes,
                                module_pattern=".*", unit_level=None, auto_resident_auxiliaries=False,
                                **store_kwargs):
    if not store_kwargs.get("native_transport_slot_size_bytes"):
        raise ValueError("component ownership requires native immutable file transport")
    layout = discover_component_layout(root, store_kwargs.get("file_slices"),
                                       buffer_limit_bytes=component_buffer_limit_bytes,
                                       module_pattern=module_pattern, unit_level=unit_level,
                                       auto_resident_auxiliaries=auto_resident_auxiliaries)
    adjusted_kwargs, lifetime_charge = _component_lifetime_store_kwargs(layout, library, store_kwargs)
    store = ModelArenaWeightStore(library, payload_bytes=layout.payload_bytes, **adjusted_kwargs)
    adapter = ComponentArenaAdapter(store)
    try:
        report = adapter.attach_component(layout)
        return _record_component_lifetime_charge(
            adapter, layout, report, lifetime_charge, store_kwargs.get("resident_budget_bytes"),
            adjusted_kwargs["resident_budget_bytes"]), store
    except BaseException as error:
        # Never close backing if alias/event cleanup cannot prove release.
        from .source_cache import _run_cleanup_preserving_error

        def cleanup():
            adapter.close()
            store.close()
        _run_cleanup_preserving_error(cleanup, "component attachment cleanup", error)
        # Retain the owning adapter for diagnostics/retry after cleanup failure.
        error.component_adapter = adapter
        raise


def attach_vmm_fast(root, library, *, component_buffer_limit_bytes=1024**2,
                    module_pattern=".*", unit_level=None, float8_weight_only=False, **store_kwargs):
    """Attach all immutable component weights through the native unit engine."""
    attach = attach_component_parameters
    if float8_weight_only:
        from .quantized_arena_adapter import attach_float8_component_parameters

        attach = attach_float8_component_parameters
    else:
        store_kwargs["auto_resident_auxiliaries"] = True
    return attach(root, library, component_buffer_limit_bytes=component_buffer_limit_bytes,
                  module_pattern=module_pattern, unit_level=unit_level, **store_kwargs)
