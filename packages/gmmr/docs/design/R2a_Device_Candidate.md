# R2a — Transaction-owned device candidates (experimental)

Base: GMMR 2.0.1, 6ace0712a3ed933c084815d19605d331f936a387.

R2a is a narrow, algorithm-independent primitive for kernels that produce an
entire physical Page. It reuses DevicePool, PageResidencyManager workspace
allocation, DeviceLease events, PackedStagingStore and Transaction publication.
It does not create another GPU allocator or mutate a published PageVersion.

```python
with handle.begin_transaction() as tx:
    for coordinate in coordinates:
        with handle.lease_device_page(coordinate, snapshot=tx.base_snapshot) as src:
            with src.use_on():
                with tx.device_candidate(coordinate) as out:
                    out[...] = src.view() + 1  # illustrative kernel; expression may allocate scratch
    tx.commit()
```

For CUDA, the candidate scope selects the given stream or the current stream
on the pool device. Inputs and other scratch must be leased and ordered by the
caller on that same stream. The output must be fully initialized. The returned
NumPy/Torch view is borrowed; it must not escape or be used on another stream.
Raw views are not a security boundary. GMMR cannot verify arbitrary kernel
writes or automatically account for external allocations.

Lifecycle: allocate -> lease -> kernel -> record completion -> fence ->
blocking D2H -> stage complete Page -> free output -> ordinary Manifest CAS.
A body, event, D2H, storage, or cleanup failure poisons the transaction;
rollback is required. Cleanup is retried from rollback if a device fence
cannot be confirmed. Commit/read/write/resize/relayout are blocked while a
candidate scope is active. Ordinary Transaction only; GroupTransaction is
not enabled. One output candidate at a time, serial caller/control path.
No automatic source copy or partial-page initialization. Unchanged pages
remain shared through normal COW. Edge pages use their valid shape.

The output consumes the same DevicePool as inputs; the allocator may evict
unleased resident replicas. The host readback is synchronously materialized
for one Page, with a conservative local Host-window check and storage admission.
No pinned staging or overlapping writeback yet. This is not a hard total
process HBM/Host bound, nor is it zero-copy. R2b must define legal MemT
tile dependencies and how logical heads map to physical Pages before native
kernel integration. This API is experimental, not promoted to Stable.

Validation: targeted tests are provided; no GPU or integration result claimed.

## Focused validation

```bash
python -m pytest tests/device/test_device_candidate.py -q
```

The tests cover full and edge pages, old Snapshot isolation, reuse of untouched
PageVersions, failed body and staging, pool exhaustion, and active-scope
rollback rejection. An optional CUDA case uses an explicit stream and checks
the published payload. Tests are committed but not executed here: the sandbox
cannot resolve GitHub and the GMMR package is absent. No CUDA performance or
correctness result is claimed. Existing allocator/event tests remain relevant.
