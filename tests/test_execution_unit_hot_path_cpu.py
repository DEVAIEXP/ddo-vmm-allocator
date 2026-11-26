"""CPU contracts for the per-forward execution-unit entry path."""

from collections import defaultdict
from types import SimpleNamespace

import torch
from ddo_vmm_allocator.model_arena_adapter import ModelArenaModuleAdapter, _ModuleBinding


def binding(label, offset, nbytes):
    return SimpleNamespace(label=label, offset=offset, nbytes=nbytes,
                           stable=SimpleNamespace(device=SimpleNamespace(type="cuda")))


class CountingNative:
    def __init__(self, ceiling):
        self.ceiling, self.reads = ceiling, 0

    @property
    def fault_ceiling(self):
        self.reads += 1
        return self.ceiling

    @property
    def info(self):
        raise AssertionError("the hot path must not query the five-call info snapshot")


def test_fault_ceiling_is_read_once_per_unit_and_matches_the_per_tensor_rule():
    native = CountingNative(ceiling=100)
    adapter = ModelArenaModuleAdapter(SimpleNamespace(native=native))
    tensors = [binding("a", 0, 10), binding("b", 10, 40), binding("c", 60, 40)]
    assert adapter._exceeds_fault_ceiling(tensors) is False  # ends exactly at the ceiling
    assert native.reads == 1
    native.ceiling = 99
    assert adapter._exceeds_fault_ceiling(tensors) is True
    assert native.reads == 2
    assert adapter._exceeds_fault_ceiling([]) is False and native.reads == 2


def test_fault_ceiling_falls_back_to_the_info_snapshot():
    store = SimpleNamespace(native=SimpleNamespace(info=SimpleNamespace(fault_ceiling=8)))
    adapter = ModelArenaModuleAdapter(store)
    assert adapter._exceeds_fault_ceiling([binding("a", 4, 4)]) is False
    assert adapter._exceeds_fault_ceiling([binding("a", 4, 5)]) is True


def test_unit_entry_waits_once_per_distinct_upload_token(monkeypatch):
    waits = []

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self, stream):
            pass

        def query(self):
            return False

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "compute")
    first, second = object(), object()
    tensors = [binding("a", 0, 4), binding("b", 4, 4), binding("c", 8, 4)]
    store = SimpleNamespace(
        _native_shard_transport=None, _staging_pool=None, _device_ordinal=0, _debug_faults=False,
        _runtime_stats=defaultdict(int), wait_for_compute=waits.append,
        fault_and_copy_group_if_needed=lambda bindings: [first, first, second],
    )
    adapter = ModelArenaModuleAdapter(store)
    module = torch.nn.Identity()
    state = _ModuleBinding("unit", module, tensors, {})
    adapter._execution_units = [state]
    adapter._register_execution_unit(state)
    module(torch.ones(1))
    assert waits == [first, second]
    assert len(adapter._pending_unpins) == 1 and adapter._pending_unpins[0][1] == tensors


def test_pending_unpins_are_collected_in_order_and_stop_at_the_first_running_event():
    queries, released = [], []

    class Event:
        def __init__(self, name, done):
            self.name, self.done = name, done

        def query(self):
            queries.append(self.name)
            return self.done

        def synchronize(self):
            self.done = True

    store = SimpleNamespace(unpin=lambda binding: released.append(binding))
    adapter = ModelArenaModuleAdapter(store)
    adapter._pending_unpins = [(Event("first", True), ["a"]), (Event("second", False), ["b"]),
                               (Event("third", True), ["c"])]
    adapter._collect_temporary_lifetimes()
    assert released == ["a"] and queries == ["first", "second"]
    assert [bindings for _, bindings in adapter._pending_unpins] == [["b"], ["c"]]
    adapter._collect_temporary_lifetimes(wait=True)
    assert released == ["a", "b", "c"] and adapter._pending_unpins == []
