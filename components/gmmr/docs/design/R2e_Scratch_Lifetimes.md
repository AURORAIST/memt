# R2e.2 — fixed-order scratch lifetimes

An optional ScratchLifetimePlan extends DeviceComputeScope. Adapters declare
inclusive first/last phases for each named ScratchSpec. Equal endpoints
conflict. Deterministic slot assignment reuses an expired slot, then lays
out all slots in one aligned arena allocated from the existing DevicePool.
It reports aligned arena bytes, unshared bytes and logical peak live bytes.
This greedy packing is not guaranteed optimal. No lifetime inference,
arbitrary DAG scheduling, or new allocator.

The phase index only advances. The scope refuses a view outside its declared
lifetime and verifies the caller's compute stream. Same-stream FIFO ordering
allows address reuse without a host synchronization at every phase. The
adapter must not retain/use an expired raw view or access scratch from DMA or
other streams; that is a trusted kernel contract. Whole arena is reserved
for the layer and fenced before release. This is address reuse, not dynamic
return of individual regions to the pool. The old no-lifetime mode is unchanged.

Joint admission charges arena capacity (including allocation alignment)
plus the managed Page working-set estimate. Projection/WY allocations that
do not use destination pointers remain outside this arena and subject only
to ExternalCudaEnvelope. This does not establish a hard whole-process HBM cap.
Two focused tests added; actual repository execution is not yet verified.
