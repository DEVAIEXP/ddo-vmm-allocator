"""CPU contract for immutable arena geometry observations."""
from types import SimpleNamespace
from ddo_vmm_allocator.model_arena_adapter import ModelArenaWeightStore


def test_fixed_geometry_queried_once_but_residency_not_cached():
    class Native:
        reads = 0

        @property
        def info(self):
            self.reads += 1
            return SimpleNamespace(address=4096, page_size=512, virtual_size=8192,
                                   resident_size=self.reads)

    store = ModelArenaWeightStore.__new__(ModelArenaWeightStore)
    store.native = Native()
    for _ in range(10):
        assert (store.address, store.page_bytes, store.virtual_bytes) == (4096, 512, 8192)
    assert store.native.reads == 1
    assert store.native.info.resident_size == 2
