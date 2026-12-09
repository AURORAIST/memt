# R2d — Bound-transaction two-slot pipeline (experimental)

This is not a new allocator or replacement for the existing map executor.
The ordinary `OverlappedStreamingExecutor` owns its transaction and publishes
it on return. MemT needs one transaction across multiple memory layers, so
`execute_page_output_pipeline` reuses asynchronous residency, `DeviceLease`
Events, `PinnedHostStagingPool`, and transaction-owned staging without committing.

A Tile owns immutable input leases, a private output allocation, optional
policy workspace, and (when declared) its own Scratch lifetime arena. H2D uses
a separate stream; the caller's compute stream waits on upload Events. D2H
waits on output compute Events and writes into a fixed staging slot. The first
output readback is queued after the next Tile is submitted, avoiding an early
copy-engine wait. At most two Tiles are live; the oldest is fenced, staged,
and retired before another Tile is admitted. The call drains before returning.
A CUDA implementation can overlap work, but CPU ownership tests do not prove
physical transfer/compute overlap.

## Optional live selector

The default path retains declaration-order or explicit-coordinate execution.
The optional selector receives a bounded tuple of ready `PageTilePlan`s and
returns one coordinate. It is invoked after previous launches, so a planner
can inspect current in-flight Page leases, output/workspace allocations, and
`UPLOADING` versions before selecting the next Tile. The callback must be
read-only: it must not allocate, pin, evict, or submit device work. It cannot
change the two-slot bound or bypass the real allocator.

When every Tile in the current ready window is blocked but an older Tile is
still in flight, the pipeline drains exactly the oldest flight and takes a new
observation. If the window remains blocked with no in-flight work to retire,
it raises rather than spinning, widening the window, or retrying a kernel.
Earlier staged Pages remain inside the caller-owned transaction and are
rolled back if the invocation fails.

## Scratch lifetime

An optional `ScratchLifetimePlan` is instantiated once per in-flight Tile,
not once per Runtime. Each Tile gets a separate arena allocation from the
existing `DevicePool`; non-overlapping named values may reuse offsets within
that Tile on the same compute stream. The arena's `DeviceLease.use_on(compute)`
records the completion Event, and release is deferred by the normal lease/pool
lifecycle. H2D and D2H streams never access Scratch. There is no cross-Tile
arena sharing, no cross-stream phase reuse, and no `DeviceComputeScope` singleton
held across multiple in-flight Tiles.

Admission conservatively charges two maximum Tile footprints, including
per-allocation alignment and one Scratch arena per slot, two input sets, fixed
pinned upload/output slots, and the pageable Host working window. It does not
assume cross-Tile Page sharing. This is an upper estimate, not a reservation or
whole-process bound. Fragmentation and other owners can still block dispatch;
the live selector filters known obstructions, and the allocator remains
authoritative. Explicit pipeline requests reject an insufficient static budget
rather than silently falling back to serial execution.

The transaction blocks read/write/commit while the pipeline owns candidate
buffers. Any error poisons the whole transaction; cleanup fences the pipeline
streams before releasing owners. The caller must keep snapshots and external
operands alive and use the supplied compute stream. A fatal CUDA fence or
residency cleanup failure can leave resources reserved; there is no recovery
guarantee for a broken device. Query-only execution and external model
allocations are outside this pipeline's accounting.

Real CUDA numerical conformance, pinned DMA overlap, and speedup must be
measured on a CUDA host. The CPU backend validates ownership and rollback only.
