# Native contracts and ownership

## Unified VMM Fast component adapter

`attach_vmm_fast` selects dense or saved-FP8 component ownership and uses the
same native execution-unit engine. Geometry is passed per attachment, including
nested module-list layouts; it is not configured through a process-wide switch.
Persistent sources retain immutable descriptors/native bytes. Bounded native
rings deliver payloads, and GPU look-ahead follows the observed execution queue.
The old Linear-only fronts and Python staging/source speculation are removed.
The protected NVMe baseline continues to use its region/weight-arena path.

## Recovery notification control

The optional `ddo_vmm_set_recovery_warns_v1(0|1)` export changes a process-wide,
atomic console-notification flag without CUDA calls, waits or allocation changes.
New builds default to quiet successful recovery. Opt-in enables transient
materialization refusal details and successful capacity-transaction notices.
Failed transaction reports and final allocation failures remain visible.
Capacity receipts and counters are recorded regardless of console verbosity.
Invalid flag values are refused without changing the previous value. Libraries
without this export preserve their existing behavior; bindings report control
as unavailable rather than claiming that old binaries were silenced.

## Checked PyTorch allocation boundary

PyTorch's `CUDAPluggableAllocator` publishes a null pointer returned by the
native allocator as tensor storage without raising, so a final allocation
refusal surfaces later as an illegal memory access. The optional Windows and
Linux module `native/torch_bridge` (a separate Torch-linked project, never part of
the Driver-only library) registers the same `ddo_vmm_torch_malloc`/`free`
exports of the already-loaded library through `createCustomAllocator`; it does
not load the library itself. Successful pointers and frees pass unchanged.
A null result never reaches PyTorch: when `ddo_exp_segmented_last_refusal`
reports a capacity transaction for the same request with termination 2, 3, 4
or 8 it raises `torch.OutOfMemoryError` with the requested size and
termination; any other null (completion/driver errors, rollback retention,
no matching report) raises `RuntimeError` without claiming out-of-memory.
The installer uses the module only when `ddo_vmm_torch_bridge.json` next to the
library matches the running PyTorch version and git revision, CPython tag,
platform and module SHA256; otherwise the plain `CUDAPluggableAllocator` path
is used unchanged. `DDO_VMM_TORCH_BRIDGE=0` disables it, `=1` requires it.
`installed_allocation_boundary()` reports `checked` or `unguarded`.

## Optional execution-slot backing reclaim

Execution pools expose additive `reclaim_idle`, `configure_reclaim` and
`reclaim_stats` C ABI functions. Reclaim preserves the virtual address and releases
physical pages only from an unleased, materialized slot after a CPU-visible
successful last-consumer event query. A pending event refuses reclamation without
synchronizing. The next acquisition materializes backing through the ordinary
fault path; the adapter must upload the weights again before consumption.

The registry serializes pool lifetime against allocation callbacks, with lock
order registry, pool, arena. Allocation callbacks use nonblocking lookup/locks.
Completion or partial unmap/release failure poisons the slot and retains ownership;
acquisition and close refuse unsafe reuse. Successfully released bytes remain
accounted even if a later page fails. This is not driver-loss recovery.

Automatic reclaim is disabled by default. Windows opt-in uses DXGI local-budget
headroom and a configured margin, releasing at most one eligible idle slot per
allocation request. Missing observations refuse the request. Busy slots are never
forced free. Linux refuses this automatic policy; explicit native reclamation is
a separate platform validation target. No physical local-VRAM placement is
guaranteed by virtual-address stability or resident byte counters.

Stats schema 1 has 16 uint64 fields: schema, count, enabled, margin bytes, queries,
triggers, busy decisions, reclaim operations, released bytes, recreations,
recreated bytes, unavailable observations, failures and three reserved zeros.
Older artifacts without these optional exports report unavailable statistics and
refuse explicit enablement. There is no activation eviction or codec dependency.

## Segmented capacity transaction

When the Driver refuses new backing for a segmented Torch-pool lease, the pool
runs one capacity transaction for that request. Its target is the refused
deficit plus a 64 MiB margin, rounded up to whole units: on a driver that does
not oversubscribe (native Linux), part of the memory `cuMemGetInfo` reports as
free cannot be obtained through `cuMemCreate`, so releasing exactly the deficit
could leave the retry one unit short. Three tiers run in order until the target
is met: completed dead units (event query only, never a wait), unpinned arena
pages, then a bounded fence wait. The transaction then makes exactly one retry.
Its termination keeps the deficit meaning (`no_release`, `partial_release`,
`retry_refused`, `quota_consumed`).

A failed transaction prints one placement line: the device free memory just
before the retry and the refused lease next to the retry's lease (owner,
offset, size, missing units, refused unit and status). It is always printed on
failure; successful recoveries print it only with recovery warnings, and the
per-call Driver `CUDA_ERROR_OUT_OF_MEMORY` line is likewise a recovery warning.

A model-arena page refusal also releases the completed dead units of segmented
owners in the same context, with the Tier 1 rule, up to the page plus the same
margin. Whole-backing recovery skips segmented owners, so without this an arena
page refusal released nothing and the module fell back to a temporary upload.

## WDDM local-budget ceiling

`ddo_exp_configure_local_ceiling(enabled, reserve_bytes)` is a cold setting,
refused after the first pool allocation; enabling returns 3 on builds or
platforms without it (Windows, segmented Driver, automatic segmented owners and
timing counters). When enabled, a segmented unit creation whose size would take
the DXGI local usage above the local budget minus the reserve is refused before
the Driver call with `CUDA_ERROR_OUT_OF_MEMORY`, so the existing capacity
transaction rolls back, releases completed dead units and unpinned arena pages,
and makes its single retry. The retry and the soft retry bypass the ceiling:
when a refused request's transaction released nothing (`no_release`) or its
recovery quota was already used, the request is attempted once more through the
Driver unchanged, and that deferral is not reported as a failure. A real Driver
refusal after the retry stays final.

One DXGI observation serves a 100 ms window; bytes admitted since then are added
to its usage, and a refusal invalidates it. An unavailable observation never
refuses. Model-arena pages are never refused: above the budget, the first page
of a fault range releases completed idle pool backing (query only, no waits)
before its creation. Non-segmented regions, pinned host memory and the
non-local segment are outside the ceiling.

`ddo_exp_local_ceiling_stats_v1` reports 6 uint64 fields: enabled, reserve
bytes, refusals, soft retries, unobserved decisions and arena reliefs (process
lifetime). The installer applies it from `local_budget_ceiling`
(`DDO_VMM_LOCAL_BUDGET_CEILING`): `auto` enables it on Windows with automatic
segmented owners and stays off on a binary without it; `on` refuses instead.

## General ownership

The implementation is model-agnostic and uses CUDA Driver API C ABI handles.
Python adapters bind physical weight payloads without replacing backend math.
Retained sources own descriptors and immutable identity metadata; an independently
retained owner survives close of the original. Serialize operations with close on
the same owner. Positioned Windows/POSIX reads must never publish partial payloads.
Native persistent cache storage contains bytes, not loader CPU tensors. Separate
storage and CUDA registration ceilings; unregistering retains bytes. Host pressure
or explicit safe clear may remove unleased content. Source tickets/batches retain
owners until outstanding reads/DMAs complete; clear/close must refuse live ownership.
Arena virtual addresses stay stable. Physical pages are materialized, signed,
unpinned and evicted only after last-consumer events permit reuse. Registered
rings/reusable slots and native immutable batches must not be recycled early.
Partial submission failures retain ownership until completion is proven.
Physical allocation failure preserves the CUDA driver result. Only explicit
CUDA out-of-memory may enter the existing allocation-pressure recovery path;
other driver/context failures return CUDA_ERROR without capacity eviction or a
new model-arena capacity boundary. This classification does not establish that
CUDA out-of-memory was caused by host commit exhaustion or permit driver recovery.
Temporary fallback remains event-safe and observable; do not force-free a region
after poisoned CUDA completion or promise driver-loss recovery.
Execution buffers may combine file-backed weights and retained CPU tensors.
Only file-backed bindings enter immutable source batches; CPU payloads copy into
the existing destination views on the same upload stream. A completion event
covers both sources before consumption. Buffer reuse still requires the native
last-consumer fence, including after partial upload failure. File-only batches
retain their original transport path. This contract does not establish full-model
LoRA or quantization support.
At an exclusive pre-execution boundary, `ModelArenaModuleAdapter.cpu_source_intervals()`
reports integer address/byte ranges for every retained CPU payload binding.
It does not copy, release or retain additional tensors, and refuses unsupported
layouts. Callers must verify completeness against native binding counts and
reject overlapping mutations. This snapshot does not prove DMA completion or
permit concurrent rebinding, execution or close.
Admission observes physical/commit/cgroup/process bounds and fails conservatively
on unknown metadata. The canonical cgroup mount-root fix preserves those bounds.
Eager host-ring storage checks Windows/Linux RAM and commit headroom even without
an active cache ceiling, retaining the configured reserve when present. Unknown
or insufficient observations refuse allocation. Platform allocation failures copy
the original Win32/errno code before cleanup; this text does not itself establish
causality or provide a typed Python exception. Observation cannot reserve memory
against concurrent allocations by other processes.
An enabled Windows DXGI budget guard refuses materialization when its observation
fails. That failure returns CUDA_ERROR without pressure eviction or a new arena
capacity boundary. Observed insufficient headroom retains the existing pressure
path. Budget/reserve checks use subtraction after bounds checks, avoiding unsigned
overflow. Existing disabled-guard and model-arena WDDM placement choices remain.
Ceilings never grow automatically. WSL registration constraints are independent
from storage and GPU residency; WDDM behavior is not emulated on Linux.
Profiles/reports are consumed through DDO's public interface, not host internals.

## Component execution-unit geometry

Component ownership streams each execution unit through one of two reserved
execution slots sized by the largest unit, inside the existing weight ceiling.
Unit size therefore decides how much of a ceiling can hold resident weights.
`execution_unit_geometry.py` chooses the units from module structure and measured
parameter bytes, never from class or model names, and the component adapter only
consumes its result. There are two layouts:

- **`flat_list`** keeps every parameter in its outermost `ModuleList` item, or in
  its owning module when no list encloses it. Flat stacks, such as the
  transformer blocks of a DiT, stay on this historical layout because no item
  dominates the component.
- **`nested_list`** replaces a dominating unit (above 1/16 of the component's
  parameter bytes) by its inner `ModuleList` items, repeatedly, when those items
  hold at least 90% of its bytes. Nested stacks, such as UNet down and up blocks
  that hold attention and resnet lists, take this layout. Parameters the split
  parent owns directly, such as the norms and projections used around its
  children, become component-lifetime resident state, at most 1/16 of the
  component's bytes in total, charged against the weight ceiling. A split whose
  parent state is aliased by a child, exceeds that bound or yields fewer than two
  units is refused, and that unit keeps its flat assignment.

A component whose flat units all stay within the dominance bound keeps its exact
flat assignment. The FP8 component route keeps `flat_list`. Component reports
carry `execution_unit_geometry`, `split_units` and `split_parent_resident_bytes`.
`GEOMETRY_VERSION` changes whenever assignment can change for an unchanged model,
so measured budgets keyed on geometry can be told apart.

## Units that run again within their block

A caller may run part of a block several times in one pass, for example a
feed-forward over row chunks, so the units of one block enter as
`norm2, ff, norm2, ff, ...`. A unit that already ran among the trailing units
sharing the parent module path of the last unit (the block in progress) is a
re-entry, decided from module paths only:

- the observed execution plan stays valid and issues no new look-ahead; the
  next planned unit is still validated, and a learning pass still learns;
- the look-ahead already issued for the following unit is not cancelled;
- with the two native execution slots, a re-entering unit whose consumed
  weights are still in the slot it is handed reuses them without a copy. Reuse
  requires that the same compute stream consumed that upload, that no other
  upload entered the slot, that it was not a cancelled look-ahead, and that the
  native reclaim counters are unchanged.

A repeat of a unit from an earlier block still invalidates the plan, as before.
Reports count `execution_unit_reentries`, `execution_buffer_reuses` and
`execution_buffer_reused_bytes`.

## Blocks skipped within a pass

A caller may skip whole blocks on some passes, for example a step cache that
reuses a span's update from an earlier denoising step, so the next unit to run
begins a later block than the plan expects. A unit's block is its module path
up to the first numeric segment (`transformer_blocks.7` for
`transformer_blocks.7.attn` and for a whole-block unit `transformer_blocks.7`).
When the planned unit begins a block and the unit that runs begins a later
block of the plan:

- the plan stays valid and resumes at the unit that ran, which issues the
  look-ahead of its successor as usual;
- the look-ahead already issued for the skipped block's first unit is
  cancelled, as for any unit that runs without a prefetch.

A jump into the middle of a block, a backward jump and units without a module
list index still invalidate the plan for the rest of the pass. Reports count
`execution_block_skips` (jumps) and `execution_skipped_units`.

## Windows execution-slot pressure during allocator reuse

When execution-backing reclaim is explicitly enabled, the Windows native Torch
allocator also checks current pressure on existing-backing allocation paths.
It enters before the Torch pool/cache locks, after the existing request/context
validation where applicable. Registry and execution-pool lookup remain try-lock
operations. Disabled policy returns before registry lookup or clock observation.

Each eligible execution pool limits reuse checks to one per 250 ms. Existing
growth checks remain immediate and postpone the next reuse check. Reuse assesses
current DXGI budget/usage against the configured margin; it does not pretend that
reusing existing backing requires another physical allocation. Unknown budget
observations retain the existing conservative error behavior.

Only observed pressure permits an idle-slot reclaim attempt. The existing lease,
completion and poisoned-ownership checks remain authoritative: pending or live
buffers are retained, at most one completed idle slot is released per check, and
backing is recreated only upon subsequent acquisition. No timer thread, extra
CUDA synchronization, periodic forced recreation or Python scheduling is added.
The WDDM reuse hook is compiled out on Linux/WSL. Public C ABI and default
enablement are unchanged. Compilation and CPU cadence tests do not establish
GPU lifecycle safety or model performance; those require separate validation.

## Internal mapping observation

The optional Windows `DDO_VMM_MAPPING_TRACE` build feature is off by default.
Its internal versioned ABI records map, unmap and release call arguments,
original driver results and QPC call brackets. It adds no CUDA queries, events,
waits, retries or residency decisions. Recording starts only through explicit
CPU setup with a row capacity and byte limit; rows are 128 bytes. Start is
one-shot. Stop refuses in-flight observed calls; snapshots are CPU copies and
do not prove GPU completion. A full buffer retains prior rows and reports
dropped records. Loss or clock failure prevents complete attribution.

Process creation identity and a bracketed UTC/QPC anchor are exported. Records
append in return order; sequence numbers identify admission order. Failed
unmap/release calls remain attempts, never evidence of completed retirement.
Zero owner/generation/role/context and an unknown device remain unavailable;
this initial observer does not classify model weights or activations. Consumers
must separately establish adapter, logical-owner epochs, access roles and clock
alignment before joining WDDM evidence. A CUDA allocation handle is not a VidMm
handle. These records alone do not report local/shared placement or lifetime
percentages. Collection must begin before the mappings of interest, otherwise
initial state remains unknown. Unsupported/disabled builds return unavailable.

With both mapping observation and the native span pool enabled, the internal
owner observation query returns copied canonical allocation metadata under the
pool lock: backing address, generation, lease, requested extent, offset, device
and stored context. It performs no CUDA calls, holds no additional owners and
does not reap fences or change pool state. Queries require the canonical storage
start, not an interior view pointer. Missing owners remain explicit; unknown
completion, role and content version are UINT64_MAX. A successful query is only
a point-in-time identity observation, never permission to unmap or reuse bytes.
The disabled/non-pool implementation returns unavailable without touching output.
