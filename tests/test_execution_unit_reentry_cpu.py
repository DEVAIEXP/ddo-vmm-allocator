"""Units of the block in progress running again (a block tail over row chunks): CPU-only contracts.

A caller may run part of a block several times, for example a feed-forward over row chunks, so the units
``norm2, ff`` of one block enter as ``norm2, ff, norm2, ff, ...``. The execution plan must stay valid and keep the
next unit's look-ahead, and an execution slot that still holds a re-entering unit's consumed weights is reused
instead of uploading them again. Every other order keeps the existing behavior.
"""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from ddo_vmm_allocator import model_arena_adapter as module
from ddo_vmm_allocator.model_arena_adapter import _ObservedExecutionQueue


def units(*names):
    return [SimpleNamespace(module_name=name) for name in names]


BLOCKS = ("blocks.0.norm1", "blocks.0.attn", "blocks.0.norm2", "blocks.0.ff",
          "blocks.1.norm1", "blocks.1.attn", "blocks.1.norm2", "blocks.1.ff")


def test_block_tail_repeats_keep_the_plan_and_issue_no_look_ahead():
    n1, attn, n2, ff, m1, mattn, m2, mff = units(*BLOCKS)
    queue = _ObservedExecutionQueue([n1, attn, n2, ff, m1, mattn, m2, mff])
    queue.begin_pass()
    assert queue.consume(n1) is attn and queue.consume(attn) is n2
    assert queue.consume(n2) is ff and queue.consume(ff) is m1
    for _ in range(3):  # three more row chunks of the block tail
        assert queue.consume(n2) is None and queue.consume(ff) is None
    assert queue.valid
    assert queue.consume(m1) is mattn  # the plan continues where it was
    assert queue.consume(mattn) is m2 and queue.consume(m2) is mff
    assert queue.consume(mff) is None and queue.valid


def test_repeats_outside_the_block_in_progress_still_invalidate():
    n1, attn, n2, ff, m1, *_ = units(*BLOCKS)
    queue = _ObservedExecutionQueue([n1, attn, n2, ff, m1])
    queue.begin_pass()
    for state in (n1, attn, n2, ff, m1):
        queue.consume(state)
    assert queue.consume(ff) is None and not queue.valid  # an earlier block's unit is a changed order


def test_unknown_states_never_count_as_repeats():
    a, b = SimpleNamespace(name="a"), SimpleNamespace(name="b")
    queue = _ObservedExecutionQueue([a, b])
    queue.begin_pass()
    assert queue.consume(a) is b
    assert queue.consume(a) is None and not queue.valid  # existing behavior without module paths


def test_learning_pass_accepts_block_tail_repeats():
    states = units(*BLOCKS)
    n1, attn, n2, ff, m1, mattn, m2, mff = states
    queue = _ObservedExecutionQueue(list(states), learn=True)
    queue.begin_pass()
    for state in (n1, attn, n2, ff, n2, ff, n2, ff, m1, mattn, m2, mff, m2, mff):
        assert queue.consume(state) is None
    queue.begin_pass()
    assert queue.learned and not queue.learn_failed and queue.states == states


def test_learning_pass_still_rejects_other_repeats():
    states = units(*BLOCKS[:5])
    n1, attn, n2, ff, m1 = states
    queue = _ObservedExecutionQueue(list(states), learn=True)
    queue.begin_pass()
    for state in (n1, attn, n2, ff, m1, ff):
        queue.consume(state)
    queue.begin_pass()
    assert queue.learn_failed and not queue.learned


class Pool:
    capacity_bytes, slots, resident_bytes = 512, 2, 1024

    def __init__(self, *args, **kwargs):
        self.leased, self.next, self.trace = set(), 0, []
        self.arenas = [SimpleNamespace(info=SimpleNamespace(address=4096 + i * 1024)) for i in range(2)]
        self.stats = {"reclaims": 0, "recreations": 0}

    def acquire(self, stream):
        for step in range(2):
            slot = (self.next + step) % 2
            if slot not in self.leased:
                self.leased.add(slot)
                self.next = 1 - slot
                return slot, self.arenas[slot]
        raise RuntimeError("busy")

    def release(self, slot, stream):
        self.leased.remove(slot)

    def reclaim_stats(self):
        return dict(self.stats)

    def close(self):
        pass


@pytest.fixture
def buffers(monkeypatch):
    uploads = []
    monkeypatch.setattr(module, "NativeExecutionPool", Pool)
    monkeypatch.setattr(module, "cuda_uint8_tensor_from_address",
                        lambda address, size, **kwargs: (torch.zeros(size, dtype=torch.uint8), None))
    store = SimpleNamespace(_library=None, native=None, _device_ordinal=0, _upload_stream="upload",
                            _backing="device", _runtime_stats=defaultdict(int),
                            _native_shard_transport=SimpleNamespace(
                                upload_batch=lambda bindings, arena, stream: uploads.append(arena) or "ready"))
    return module.NativeExecutionBuffers(store, 12), store, uploads


def binding(label):
    from ddo_vmm_allocator.model_arena_adapter import _TensorBinding

    source = torch.zeros(3, dtype=torch.float32)
    return _TensorBinding(None, "weight", source, object(), source, 9000, 12, label=label)


def test_a_consumed_slot_is_reused_by_the_same_stream(buffers):
    pool, store, uploads = buffers
    ff = [binding("blocks.0.ff.weight")]
    first = pool.upload(ff, consumer_stream="compute")
    pool.finish_compute(first, "compute")
    look_ahead = pool.upload([binding("blocks.1.norm1.weight")])  # the next unit holds the other slot
    again = pool.upload(ff, consumer_stream="compute")
    assert again.slot == first.slot and again.ready is None and again.views is first.views
    assert len(uploads) == 2
    assert store._runtime_stats["execution_buffer_reuses"] == 1
    assert store._runtime_stats["execution_buffer_reused_bytes"] == 12
    pool.finish_compute(again, "compute")
    pool.cancel(look_ahead)


@pytest.mark.parametrize("case", ["no_consumer", "other_stream", "cancelled", "overwritten", "reclaimed"])
def test_reuse_is_refused_whenever_the_content_is_not_proven(buffers, case):
    pool, store, uploads = buffers
    ff = [binding("blocks.0.ff.weight")]
    first = pool.upload(ff, consumer_stream="compute")
    if case == "cancelled":
        pool.cancel(first)  # never consumed by compute
    else:
        pool.finish_compute(first, "compute")
    if case == "overwritten":
        other = pool.upload([binding("blocks.0.attn.weight")])  # rotation: slot 1
        pool.finish_compute(other, "compute")
        other = pool.upload([binding("blocks.0.attn.weight")])  # slot 0 now holds another unit
        pool.finish_compute(other, "compute")
    if case == "reclaimed":
        pool.pool.stats["reclaims"] += 1
    stream = {"no_consumer": None, "other_stream": "other"}.get(case, "compute")
    before = len(uploads)
    lease = pool.upload(ff, consumer_stream=stream)
    assert lease.ready == "ready" and len(uploads) == before + 1
    assert store._runtime_stats["execution_buffer_reuses"] == 0
    pool.finish_compute(lease, "compute")


def test_no_cuda_initialized():
    assert not torch.cuda.is_initialized()
