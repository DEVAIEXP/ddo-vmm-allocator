"""CPU contracts for the flat and nested execution-unit geometries.

Synthetic modules stand in for a flat DiT-like stack and a nested UNet-like
stack; nothing here names a model class or touches CUDA.
"""

import pytest
import torch

from ddo_vmm_allocator.component_arena_adapter import discover_component_layout
from ddo_vmm_allocator.execution_unit_geometry import (
    BLOCK_CHILD, FLAT_LIST, NESTED_LIST, inner_list_unit, outermost_list_unit, resolve_unit_geometry,
)

D = 16


class FileSlices:
    """Every source counts as file backed; layout discovery only looks it up."""

    def lookup(self, source):
        return ("file", source.data_ptr())


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(D, D)
        self.to_out = torch.nn.ModuleList([torch.nn.Linear(D, D), torch.nn.Dropout(0.0)])


class FlatBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(D)
        self.attn = Attention()
        self.ff = torch.nn.Sequential(torch.nn.Linear(D, 4 * D), torch.nn.Linear(4 * D, D))


class FlatStack(torch.nn.Module):
    """DiT-like: one flat list of similar blocks."""

    def __init__(self, blocks):
        super().__init__()
        self.proj_in = torch.nn.Linear(D, D)
        self.transformer_blocks = torch.nn.ModuleList([FlatBlock() for _ in range(blocks)])
        self.proj_out = torch.nn.Linear(D, D)


class Transformer2D(torch.nn.Module):
    """Parent state used around its children: norm, proj_in and proj_out."""

    def __init__(self, blocks=4):
        super().__init__()
        self.norm = torch.nn.GroupNorm(4, D)
        self.proj_in = torch.nn.Linear(D, D)
        self.transformer_blocks = torch.nn.ModuleList([FlatBlock() for _ in range(blocks)])
        self.proj_out = torch.nn.Linear(D, D)


class Resnet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(D, D, 3)
        self.conv2 = torch.nn.Conv2d(D, D, 3)


class DownBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attentions = torch.nn.ModuleList([Transformer2D()])
        self.resnets = torch.nn.ModuleList([Resnet(), Resnet()])


class NestedStack(torch.nn.Module):
    """UNet-like: list items that hold lists of blocks."""

    def __init__(self):
        super().__init__()
        self.conv_in = torch.nn.Conv2d(4, D, 3)
        self.down_blocks = torch.nn.ModuleList([DownBlock(), DownBlock()])
        self.conv_out = torch.nn.Conv2d(D, 4, 3)


def layout(root, **kwargs):
    return discover_component_layout(root.eval(), FileSlices(), buffer_limit_bytes=0, **kwargs)


def unit_names(result):
    return [name for name, _, _ in result.units]


def test_component_pattern_changes_boundaries_without_dropping_weights():
    root = FlatStack(blocks=4).eval()
    explicit = layout(root, module_pattern=r"transformer_blocks\.\d+$", unit_level="block_child")
    automatic = layout(root, unit_level="block_child")
    assert explicit.capacity_snapshot() == automatic.capacity_snapshot()
    assert sum(group.nbytes for group, _, _ in explicit.parameters) + sum(
        group.nbytes for group, _ in explicit.component_lifetime_parameters
    ) == sum(parameter.numel() * parameter.element_size() for parameter in root.parameters())
    assert "proj_in" in unit_names(explicit) and "proj_out" in unit_names(explicit)


def test_component_pattern_groups_sequential_blocks_without_a_module_list():
    root = torch.nn.Module()
    root.stack = torch.nn.Sequential(FlatBlock(), FlatBlock())
    root.head = torch.nn.Linear(D, D)
    result = layout(root, module_pattern=r"stack\.\d+$", unit_level="block")
    assert unit_names(result) == ["stack.0", "stack.1", "head"]


def test_component_pattern_rejects_no_match_before_mutation():
    root = FlatStack(blocks=2).eval()
    pointers = [value.data_ptr() for value in root.parameters()]
    with pytest.raises(ValueError, match="no component execution modules matched"):
        layout(root, module_pattern="missing", unit_level="block")
    assert pointers == [value.data_ptr() for value in root.parameters()]


def test_flat_stack_keeps_the_outermost_list_layout():
    root = FlatStack(blocks=20)
    result = layout(root)
    assert result.geometry.kind == FLAT_LIST
    assert unit_names(result) == unit_names(layout(root, nested_units=False))
    assert unit_names(result) == ["proj_in", *[f"transformer_blocks.{i}" for i in range(20)], "proj_out"]
    assert result.component_lifetime_parameters == ()
    assert result.snapshot()["execution_unit_geometry"] == FLAT_LIST


def test_dominating_flat_blocks_with_small_inner_lists_are_not_split():
    # Two blocks dominate, but their only inner list (an attention output list)
    # holds a small share: splitting would make most of each block resident.
    root = FlatStack(blocks=2)
    result = layout(root)
    assert result.geometry.kind == FLAT_LIST
    assert unit_names(result) == ["proj_in", "transformer_blocks.0", "transformer_blocks.1", "proj_out"]


def test_nested_stack_streams_inner_items_and_keeps_split_parent_state_resident():
    root = NestedStack()
    flat = layout(root, nested_units=False)
    assert unit_names(flat) == ["conv_in", "down_blocks.0", "down_blocks.1", "conv_out"]
    result = layout(root)
    assert result.geometry.kind == NESTED_LIST
    expected = {"conv_in", "conv_out"}
    for block in range(2):
        expected |= {f"down_blocks.{block}.resnets.{i}" for i in range(2)}
        expected |= {f"down_blocks.{block}.attentions.0.transformer_blocks.{i}" for i in range(4)}
    assert set(unit_names(result)) == expected
    resident = {group.owners[0][2][0] for group, _ in result.component_lifetime_parameters}
    parents = [f"down_blocks.{block}.attentions.0" for block in range(2)]
    assert resident == {f"{parent}.{name}.{key}" for parent in parents
                        for name in ("norm", "proj_in", "proj_out") for key in ("weight", "bias")}
    assert result.geometry.split_parent_resident_bytes == sum(
        group.nbytes for group, _ in result.component_lifetime_parameters)
    largest = max(unit["execution_slot_payload_bytes"] for unit in result.capacity_snapshot()["units"])
    assert largest < max(unit["execution_slot_payload_bytes"] for unit in flat.capacity_snapshot()["units"]) / 4
    snapshot = result.snapshot()
    assert snapshot["execution_unit_geometry"] == NESTED_LIST and snapshot["split_units"] == 4
    assert snapshot["component_lifetime_parameter_bytes"] == result.geometry.split_parent_resident_bytes
    # Every parameter is either streamed exactly once or resident, never both.
    streamed = {id(group) for group, _, _ in result.parameters}
    lifetime = {id(group) for group, _ in result.component_lifetime_parameters}
    assert not streamed & lifetime
    assert len(streamed | lifetime) == len(list(root.parameters()))


def test_split_parent_residue_is_bounded():
    root = NestedStack()
    for block in root.down_blocks:
        # A large direct parameter on a parent would become resident state.
        block.attentions[0].register_parameter("table", torch.nn.Parameter(torch.zeros(64 * D, D)))
    result = layout(root)
    assert all(not name.endswith("transformer_blocks.0") for name in unit_names(result))
    assert {f"down_blocks.{block}.attentions.0" for block in range(2)} <= set(unit_names(result))
    assert result.geometry.split_parent_resident_bytes == 0


def test_split_parent_state_shared_with_a_child_refuses_that_split():
    root = NestedStack()
    for block in root.down_blocks:
        parent = block.attentions[0]
        parent.transformer_blocks[0].attn.to_q.weight = parent.proj_in.weight
    result = layout(root)
    assert {f"down_blocks.{block}.attentions.0" for block in range(2)} <= set(unit_names(result))


def test_geometry_helpers_follow_module_paths_only():
    items = {"a.0", "a.0.b.0", "a.0.b.1", "a.0.c.0.d.0"}
    assert outermost_list_unit("a.0.b.1.proj", items) == "a.0"
    assert outermost_list_unit("head", items) == "head"
    assert inner_list_unit("a.0", "a.0.b.1.proj", items) == "a.0.b.1"
    assert inner_list_unit("a.0", "a.0.norm", items) is None
    assert inner_list_unit("", "a.0.norm", items) is None
    owners = [(0, "a.0.b.0.x", 10), (1, "a.0.b.1.x", 10), (2, "a.0.norm", 1), (3, "head", 1)]
    geometry = resolve_unit_geometry(owners, items)
    assert geometry.kind == NESTED_LIST and geometry.split_units == ("a.0",)
    assert geometry.unit_by_path == {"a.0.b.0.x": "a.0.b.0", "a.0.b.1.x": "a.0.b.1",
                                     "a.0.norm": None, "head": "head"}
    assert resolve_unit_geometry(owners, items, allow_nested=False).kind == FLAT_LIST


@pytest.mark.parametrize("nested", [True, False])
def test_direct_root_parameters_are_never_split(nested):
    root = torch.nn.Module()
    root.register_parameter("direct", torch.nn.Parameter(torch.ones(4)))
    result = layout(root, nested_units=nested)
    assert unit_names(result) == [""] and result.geometry.kind == FLAT_LIST


def test_block_child_level_streams_direct_children_and_keeps_small_ones_resident():
    root = FlatStack(blocks=20)
    result = layout(root, unit_level="block_child")
    assert result.geometry.kind == BLOCK_CHILD
    assert result.geometry.split_units == tuple(f"transformer_blocks.{i}" for i in range(20))
    blocks = [f"transformer_blocks.{i}.{child}" for i in range(20) for child in ("attn", "ff")]
    assert unit_names(result) == ["proj_in", *blocks, "proj_out"]
    modules = dict(root.named_modules())
    assert all(module is modules[name] for name, module, _ in result.units)
    resident = {group.owners[0][2][0] for group, _ in result.component_lifetime_parameters}
    assert resident == {f"transformer_blocks.{i}.norm.{key}" for i in range(20) for key in ("weight", "bias")}
    assert result.geometry.split_parent_resident_bytes == sum(
        group.nbytes for group, _ in result.component_lifetime_parameters)
    whole = layout(root, unit_level="block")
    largest = max(unit["execution_slot_payload_bytes"] for unit in result.capacity_snapshot()["units"])
    assert largest < max(unit["execution_slot_payload_bytes"] for unit in whole.capacity_snapshot()["units"])
    assert result.snapshot()["execution_unit_geometry"] == BLOCK_CHILD
    streamed = {id(group) for group, _, _ in result.parameters}
    lifetime = {id(group) for group, _ in result.component_lifetime_parameters}
    assert not streamed & lifetime and len(streamed | lifetime) == len(list(root.parameters()))


def test_block_child_level_leaves_nested_stacks_to_the_nested_layout():
    root = NestedStack()
    assert unit_names(layout(root, unit_level="block_child")) == unit_names(layout(root, unit_level="block"))
    assert layout(root, unit_level="block_child").geometry.kind == NESTED_LIST


def test_block_child_keeps_whole_items_with_list_children_or_one_streamed_child():
    root = FlatStack(blocks=20)
    root.transformer_blocks[0].ff = torch.nn.ModuleList([torch.nn.Linear(D, 4 * D), torch.nn.Linear(4 * D, D)])
    root.transformer_blocks[3].attn = torch.nn.Identity()  # only the feed-forward would stream
    names = unit_names(layout(root, unit_level="block_child"))
    assert "transformer_blocks.0" in names  # a child is a module list: no forward to fence
    assert "transformer_blocks.3" in names  # fewer than two streamed children
    assert "transformer_blocks.4.attn" in names and "transformer_blocks.4.ff" in names


def test_block_child_tensor_shared_between_children_refuses_that_split():
    root = FlatStack(blocks=20)
    block = root.transformer_blocks[5]
    block.attn.to_q.weight = torch.nn.Parameter(torch.zeros(D, D))
    block.ff[1].weight = torch.nn.Parameter(torch.zeros(D, 4 * D))
    shared = torch.nn.Parameter(torch.zeros(D))
    block.attn.to_q.bias = shared
    block.ff[1].bias = shared
    names = unit_names(layout(root, unit_level="block_child"))
    assert "transformer_blocks.5" in names and "transformer_blocks.6.attn" in names


def test_block_child_residue_is_bounded():
    root = FlatStack(blocks=20)
    for block in root.transformer_blocks:
        block.register_parameter("table", torch.nn.Parameter(torch.zeros(16 * D, D)))
    result = layout(root, unit_level="block_child")
    assert result.geometry.kind == FLAT_LIST
    assert "transformer_blocks.0" in unit_names(result)


def test_unknown_unit_level_is_refused():
    with pytest.raises(ValueError, match="execution unit level"):
        layout(FlatStack(blocks=2), unit_level="leaf")
