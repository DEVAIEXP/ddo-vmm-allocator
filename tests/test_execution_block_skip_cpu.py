"""Whole blocks skipped within a pass (a step cache): CPU-only contracts of the observed execution plan.

A step cache may skip a span of transformer blocks on some forwards, so the next unit to run begins a later block
than planned. The plan resumes at that unit and keeps its look-ahead instead of being invalidated for the rest of the
pass. A jump into the middle of a block, a backward jump and states without module paths keep the existing
invalidation.
"""

from types import SimpleNamespace

from ddo_vmm_allocator.model_arena_adapter import _block_skip_target, _ObservedExecutionQueue, _unit_block


def units(*names):
    return [SimpleNamespace(module_name=name) for name in names]


def block_child_units(blocks):
    names = ["proj_in"]
    for block in range(blocks):
        names += [f"transformer_blocks.{block}.{child}" for child in ("norm1", "attn", "norm2", "ff")]
    return units(*names, "norm_out")


def test_block_paths_follow_the_first_module_list_index():
    assert _unit_block(SimpleNamespace(module_name="transformer_blocks.7.attn")) == "transformer_blocks.7"
    assert _unit_block(SimpleNamespace(module_name="transformer_blocks.7")) == "transformer_blocks.7"
    assert _unit_block(SimpleNamespace(module_name="transformer_blocks.7.ff.net.2")) == "transformer_blocks.7"
    assert _unit_block(SimpleNamespace(module_name="model.layers.3.mlp")) == "model.layers.3"
    assert _unit_block(SimpleNamespace(module_name="proj_in")) is None
    assert _unit_block(SimpleNamespace(name="anonymous")) is None


def test_skipped_block_children_resume_the_plan_with_look_ahead():
    states = block_child_units(6)
    queue = _ObservedExecutionQueue(states)
    queue.begin_pass()
    for state in states[:9]:  # proj_in, blocks 0 and 1
        queue.consume(state)
    assert states[9].module_name == "transformer_blocks.2.norm1"
    # Blocks 2-3 skipped: block 4 runs next and its successor is looked ahead.
    block4 = states[17]
    assert block4.module_name == "transformer_blocks.4.norm1"
    assert queue.consume(block4) is states[18] and queue.valid
    assert (queue.skips, queue.skipped_units) == (1, 8)
    for state in states[18:-1]:
        assert queue.consume(state) is not None
    assert queue.consume(states[-1]) is None and queue.valid
    queue.begin_pass()  # the next pass runs every block again
    for position, state in enumerate(states):
        expected = states[position + 1] if position + 1 < len(states) else None
        assert queue.consume(state) is expected
    assert queue.valid and queue.skips == 1


def test_skipped_whole_block_units_resume_the_plan():
    states = units("proj_in", *(f"blocks.{b}" for b in range(5)), "norm_out")
    queue = _ObservedExecutionQueue(states)
    queue.begin_pass()
    queue.consume(states[0])
    queue.consume(states[1])  # block 0
    assert queue.consume(states[4]) is states[5] and queue.valid  # blocks 1-2 skipped
    assert queue.skipped_units == 2


def test_jumps_that_are_not_whole_block_skips_still_invalidate():
    states = block_child_units(4)
    for jump_from, jump_to in ((5, 11), (5, 14), (9, 3)):
        queue = _ObservedExecutionQueue(states)
        queue.begin_pass()
        for state in states[:jump_from]:
            queue.consume(state)
        # From the start of block 1 into the middle of block 2 (norm2) or block 3 (attn), and backward into block 0.
        assert queue.consume(states[jump_to]) is None and not queue.valid
        assert queue.skips == 0
    assert _block_skip_target(states, 6, states[9]) is None  # the plan is inside block 1: not a whole-block skip
    anonymous = [SimpleNamespace(name=str(i)) for i in range(4)]
    queue = _ObservedExecutionQueue(anonymous)
    queue.begin_pass()
    queue.consume(anonymous[0])
    assert queue.consume(anonymous[2]) is None and not queue.valid


def test_block_tail_repeats_are_not_treated_as_skips():
    states = block_child_units(3)
    queue = _ObservedExecutionQueue(states)
    queue.begin_pass()
    for state in states[:5]:  # proj_in and block 0
        queue.consume(state)
    norm2, ff = states[3], states[4]
    assert queue.consume(norm2) is None and queue.consume(ff) is None  # re-entry of block 0's tail
    assert queue.consume(states[5]) is states[6] and queue.valid and queue.skips == 0
