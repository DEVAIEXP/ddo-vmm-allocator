"""Experimental execution-unit level contracts with CPU tensors; never initialize CUDA."""

from types import SimpleNamespace

import pytest
import torch

from ddo_vmm_allocator.model_arena_adapter import _ObservedExecutionQueue


def states(count):
    return [SimpleNamespace(name=str(i)) for i in range(count)]


def test_learned_order_replaces_enumeration_order():
    a, b, c = states(3)
    queue = _ObservedExecutionQueue([a, b, c], learn=True)
    queue.begin_pass()                                  # Learning pass.
    assert [queue.consume(s) for s in (c, a, b)] == [None, None, None]
    assert queue.valid
    queue.begin_pass()
    assert queue.learned and not queue.learn and queue.states == [c, a, b]
    assert queue.consume(c) is a and queue.consume(a) is b and queue.consume(b) is None
    queue.begin_pass()
    assert queue.consume(a) is None and not queue.valid  # Deviation disables look-ahead.


@pytest.mark.parametrize("sequence", [(0, 1, 1, 2), (0, 2)])
def test_repeated_or_incomplete_pass_keeps_enumeration_order(sequence):
    units = states(3)
    queue = _ObservedExecutionQueue(list(units), learn=True)
    queue.begin_pass()
    for index in sequence:
        assert queue.consume(units[index]) is None
    queue.begin_pass()
    assert queue.learn_failed and not queue.learned and not queue.learn
    assert queue.states == units
    assert queue.consume(units[0]) is units[1]          # Existing behavior afterwards.


def test_block_level_queue_never_learns():
    a, b = states(2)
    queue = _ObservedExecutionQueue([a, b])
    queue.begin_pass()
    assert queue.consume(a) is b                        # Look-ahead from the first pass, as before.
    queue.begin_pass()
    assert queue.states == [a, b] and not queue.learned


def test_auxiliary_states_outside_the_queue_are_ignored_while_learning():
    a, b = states(2)
    other = SimpleNamespace(name="aux")
    queue = _ObservedExecutionQueue([a, b], learn=True)
    queue.begin_pass()
    assert queue.consume(other) is None and queue.consume(a) is None and queue.consume(b) is None
    queue.begin_pass()
    assert queue.learned and queue.states == [a, b]


def test_no_cuda_initialized():
    assert not torch.cuda.is_initialized()
