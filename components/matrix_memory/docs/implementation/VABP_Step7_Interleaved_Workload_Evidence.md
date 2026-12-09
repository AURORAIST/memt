# VABP Step 7 — Interleaved Multi-Object Workload Evidence

**Status:** Implemented as a focused deterministic regression/workload test  
**Purpose:** Verify that VABP changes task order and that the order reduces actual DevicePool uploads.

## 1. Workload

Two MemoryObjects, A and B, each contain four 16-byte logical Pages. The DevicePool and PageResidency capacity are fixed at 64 bytes, so one complete matrix fits in the cache.

The submitted task order is deliberately interleaved:

```text
A1 -> B1 -> A2 -> B2
```

Every task is a reduction over one matrix. There are no dependencies between these read-only tasks.

## 2. VABP decision

All tasks are initially ready. The PageVersion-aware cost model sees that A1 and A2 share the same immutable PageVersions, as do B1 and B2.

It selects:

```text
A1 -> A2 -> B1 -> B2
```

The first read of A loads its four Pages; the second A read hits all four. B then replaces A in the bounded cache, and the second B read hits all four.

## 3. Observed result

| Execution | Order | Device Page uploads | Uploaded bytes |
|---|---|---:|---:|
| Declaration-order baseline | A1, B1, A2, B2 | 16 | 256 B |
| VABP | A1, A2, B1, B2 | 8 | 128 B |

The VABP estimate is 128 bytes, matching the CPU BytearrayDeviceBackend's observed 8 uploads × 16 bytes.

This is a controlled transfer-count demonstration, not a universal performance claim. It does not measure GPU latency, kernel throughput, or realistic MemT workload distributions.

## 4. What this validates

- Task reordering is not merely cosmetic: the selected order changes actual PageResidency hits and uploads.
- PageVersion identity and the AccessPlan-ordered LRU estimate predict the observed upload count for this workload.
- GMMR's existing PageResidencyManager performs all real caching and eviction; VABP only plans.

## 5. Next step

Connect the batch interface to a concrete memory adapter/workload (starting with the reference adapter, then the target memory algorithm). Measure whether real task graphs expose enough repeated PageVersion reuse to justify enabling VABP by default. Keep the scheduler opt-in until that evidence exists.
