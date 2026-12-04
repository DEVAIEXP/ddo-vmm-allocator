"""Static small-state selection; no native allocation or CUDA initialization."""

import pytest
import torch

from ddo_vmm_allocator import component_arena_adapter as api
from test_execution_unit_geometry_cpu import FlatStack, NestedStack, FileSlices


def discover(root, **kwargs):
    return api.discover_component_layout(root.eval(), FileSlices(), buffer_limit_bytes=1024**2,
                                         auto_resident_auxiliaries=True, **kwargs)


def names(groups):
    return {name for group in groups for name in group.snapshot()["names"]}


@pytest.mark.parametrize("factory,level", [(lambda: FlatStack(20), "block_child"),
                                          (NestedStack, "block_child"), (NestedStack, "block")])
def test_hierarchy_and_exact_coverage(factory, level):
    root = factory().eval()
    pointers = [p.data_ptr() for p in root.parameters()]
    baseline = api.discover_component_layout(root, FileSlices(), buffer_limit_bytes=1024**2,
                                             unit_level=level)
    result = discover(root, unit_level=level)
    assert result.geometry == baseline.geometry
    streamed = names([g for g, _, _ in result.parameters])
    resident = names([g for g, _ in result.component_lifetime_parameters])
    assert not streamed & resident
    assert streamed | resident == {n for n, _ in root.named_parameters(remove_duplicate=False)}
    mandatory = names([g for g, _ in baseline.component_lifetime_parameters])
    assert mandatory <= resident
    assert result.resident_selection["selected_groups"] > 0
    assert sum(g.nbytes for g, _, _ in result.parameters) + sum(
        g.nbytes for g, _ in result.component_lifetime_parameters) == sum(
        p.numel() * p.element_size() for p in root.parameters())
    assert pointers == [p.data_ptr() for p in root.parameters()]
    assert not torch.cuda.is_initialized()


def test_plain_linear_weights_still_stream_and_biases_become_resident():
    root = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.LayerNorm(16))
    result = discover(root)
    assert names([g for g, _, _ in result.parameters]) == {"0.weight"}
    assert names([g for g, _ in result.component_lifetime_parameters]) == {
        "0.bias", "1.weight", "1.bias"}
    assert discover(root).resident_selection == result.resident_selection


def test_aliases_are_selected_once_and_threshold_is_inclusive():
    root = torch.nn.Module()
    root.layers = torch.nn.ModuleList([torch.nn.Linear(4096, 1, bias=False) for _ in range(2)])
    root.layers[0].register_parameter("offset", torch.nn.Parameter(torch.zeros(4096)))
    root.layers[1].register_parameter("offset", root.layers[0].offset)
    result = discover(root, unit_level="block")
    assert result.resident_selection["selected_groups"] == 1
    assert result.resident_selection["selected_bytes"] == 16384
    assert result.resident_selection["parameters"][0]["names"] == [
        "layers.0.offset", "layers.1.offset"]


def test_aggregate_limit_retains_excess_auxiliaries_in_the_unit(monkeypatch):
    monkeypatch.setattr(api, "SMALL_AUXILIARY_LIMIT_BYTES", 512)
    root = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.LayerNorm(32))
    result = discover(root)
    assert result.resident_selection["selected_groups"] == 1
    assert result.resident_selection["eligible_groups"] == 3
    assert len(result.parameters) == 3


def test_standalone_small_component_keeps_its_execution_boundary():
    result = discover(torch.nn.LayerNorm(16))
    assert result.resident_selection["selected_groups"] == 0
    assert len(result.parameters) == 2
