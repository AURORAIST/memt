# GMMR Validation Record

## R6.6 unified research candidate — 2026-12-08

Commit `111232dfd81b59df2e9a987e1eba8315605772c9`: [CI run 48066100399](https://github.com/AURORAIST/gmmr/actions/runs/48066100399) completed successfully. All eight Windows/Ubuntu Python 3.10–3.13 matrix jobs and lint/build/docs/smoke succeeded. No new CUDA or performance measurements were made. See [delivery candidate and open gates](docs/design/R6.6_Delivery_Candidate_CN.md). The historical release records below are not measurements of this candidate.


## v2.0.1 — current reproducible result

Public surface unchanged from 2.0.0; this release fixes durability, GC/compaction
consistency, group-commit publication and device allocation (see
[CHANGELOG](CHANGELOG.md)).

- Windows 11, Python 3.12.7, numpy 1.26.4, torch 2.14.1+cu126 (CUDA available) →
  `python -m unittest discover -s tests` → 335 tests, 334 passed, 1 skipped.
  The single skip is the inverse CPU-only case in `test_device_pool`
  ("CUDA is available; this test covers CPU-only environments").
- `python -m memt_stack.matrix_memory --device cpu` → `GMMR 2.0.1 on cpu` … `STANDALONE RUNTIME A/B/C PASSED`.
- `python -m pyflakes gmmr tests benchmarks` → clean.
- `python -m coverage run -m unittest discover -s tests` + `coverage report` →
  87% total, gate at `fail_under = 85`.
- `python -m mkdocs build --strict` → no warnings.
- `pip wheel . --no-deps` → `gmmr-2.0.1-py3-none-any.whl`.
- Clean venv, wheel install, `gmmr --device cpu` → `STANDALONE RUNTIME A/B/C PASSED`.
- `python -m memt_stack.matrix_memory.adapters.conformance --adapter reference` → 10/10 checks,
  including the tightened `failure_rollback` (PageVersion/Manifest/pending leaks)
  and `no_hidden_allocations` (peak device bytes).

Not re-run for 2.0.1: the CUDA 4 GiB / 1 GiB end-to-end record and the WSL2 run
below are the 2.0.0 measurements. Re-run
`python -m benchmarks.standalone_e2e --size-mib 4096 --pool-mib 1024 --device cuda:0`
on a CUDA host before quoting 2.0.1 end-to-end numbers.

## v2.0.0 — previous release

- `python -m unittest discover -s tests` → 303 tests, 301 passed, 2 skipped
  (PyTorch/CUDA unavailable on this host).
- Linux (WSL2 Ubuntu, Python 3.12.3, numpy 2.5.5) →
  `python3 -m unittest discover -s tests` → 303 tests, 301 passed, 2 skipped.
  Both Windows and Linux are therefore covered by a local run, not only by the
  CI matrix.
- CUDA host (RTX 4060 Laptop, Python 3.10.20, torch 2.0.1+cu118, numpy 1.26.4) →
  `python -m unittest discover -s tests` → 303 tests, 302 passed, 1 skipped.
  The single skip is the inverse CPU-only case in `test_device_pool`
  ("CUDA is available; this test covers CPU-only environments"), so every CUDA
  assertion ran: `test_streaming_overlap` (12 cases) passed and
  `test_standalone_runtime` asserted `report.overlap_enabled is True`.
  `python -m memt_stack.matrix_memory --device cuda:0` → `GMMR 2.0.0 on cuda:0` …
  `STANDALONE RUNTIME A/B/C PASSED`.
- `python -m pyflakes gmmr` → clean.
- `python -m coverage run -m unittest discover -s tests` + `coverage report` →
  86% total, gate at `fail_under = 85`.
- `python -m mkdocs build --strict` → no warnings (API reference covers all 69
  Stable names; the freeze-list test fails the build if one is missing).
- `python -m build` + `python -m twine check dist/*` →
  `gmmr-2.0.0.tar.gz` and wheel both PASSED.
- Clean venv, wheel install, `gmmr --device cpu` →
  `GMMR 2.0.0 on cpu-test` … `STANDALONE RUNTIME A/B/C PASSED`.
- `python -m memt_stack.matrix_memory.adapters.conformance --adapter reference` → 10/10 checks.
- End-to-end standalone run (reproducible, `benchmarks/standalone_e2e.py`):
  `python -m benchmarks.standalone_e2e --size-mib 4096 --pool-mib 1024
  --device cuda:0 --out benchmarks/results/standalone_e2e_rtx4060.json`
  → `PASSED`, record in
  [`benchmarks/results/standalone_e2e_rtx4060.json`](benchmarks/results/standalone_e2e_rtx4060.json).

  | 项 | 值 |
  |---|---|
  | 环境 | RTX 4060 Laptop, Windows 10, Python 3.10.20, torch 2.0.1+cu118 |
  | 逻辑形状 | 32768 × 32768 float32（4 GiB） |
  | 设备池 | 1 GiB，Page 256 × 256 |
  | Tiles | 16384 |
  | 峰值池占用 | 1073741824 B = 池容量（未越界） |
  | 峰值常驻 Page | 1073217536 B |
  | H2D 总量 | 4294967296 B |
  | `overlap_enabled` | true |
  | 耗时 | create 15.1 s, map 217.6 s, reduce 183.8 s |
  | 数值 | 抽样 Page 与角点读取均为 `2·0+1 = 1`；归约等于面积 1.07e9（rtol 1e-6） |
  | 快照 | 提交前后 `active_snapshot_count` 由 1 归零；快照未阻止发布 |

  说明：该规模下吞吐由临时目录 staging 主导（≈20 MB/s 有效），这是"有界优先"的代价，
  不是吞吐结论；吞吐对比需要独立基准与基线（当前未做）。

API freeze: `memt_stack.matrix_memory.__all__` has 79 names and `memt_stack.matrix_memory.adapters.__all__` has 15; the
levels are frozen in `docs/api_surface_v2.0.txt`. The four private helpers
(`PageInfo`, `PageFragment`, `PageResolver`, `ObjectRecord`) were removed from
the package root in 2.0.

## v1.5.0 — reproducible result

- `python -m unittest discover -s tests` → 292 tests, 290 passed, 2 skipped
  (PyTorch/CUDA unavailable on this host).
- `python -m pyflakes gmmr` → clean.
- `python -m memt_stack.matrix_memory --device cpu` → `STANDALONE RUNTIME A/B/C PASSED`.
- `python -m memt_stack.matrix_memory.adapters.conformance --adapter reference` → 10/10 checks
  passed (describe, read_write, map, reduce, decomposition, update_modes,
  snapshot_stability, budget, failure_rollback, no_hidden_allocations).
- `python -m build --wheel` → `gmmr-1.5.0-py3-none-any.whl`.

Quality gate reproduced locally on Windows (the commands are the ones the CI
workflow runs; GitHub Actions itself has not run yet, so `C-70` stays 🟡):

| Command | Result |
|---|---|
| `python -m pyflakes gmmr` | no findings |
| `python -m compileall -q gmmr` | exit 0 |
| `python -m coverage run -m unittest discover -s tests` + `python -m coverage report` | 292 tests OK, total 86% ≥ `fail_under = 85` |
| `python -m mkdocs build --strict` | no warnings, exit 0 (`C-74`) |
| `python -m build` + `python -m twine check dist/*` | `gmmr-1.5.0.tar.gz` and wheel both PASSED |
| clean venv, `pip install dist/gmmr-1.5.0-py3-none-any.whl`, `gmmr --device cpu` | `GMMR 1.5.0 on cpu-test` … `STANDALONE RUNTIME A/B/C PASSED` |
| Python 3.13.5 venv against the same wheel, `python -m unittest discover -s tests` | 292 tests OK, 2 skipped |

M7 adapter record: the in-repository `reference` adapter and the MemT-shaped
example (`tests/adapters/examples/memt_reference.py`) both pass the conformance suite
on the CPU host. A real MemT package (`gmmr_memt`) and the 4 GiB / 1 GiB
end-to-end run are not part of this repository's CI; they must be recorded by
that separate distribution.

## v1.4.0 — reproducible result

- `python -m unittest discover -s tests` → 268 tests, 266 passed, 2 skipped
  (PyTorch/CUDA unavailable on this host).
- `python -m pyflakes gmmr` → clean.
- `python -m memt_stack.matrix_memory --device cpu` → `STANDALONE RUNTIME A/B/C PASSED`.
- `python -m build --wheel` → `gmmr-1.4.0-py3-none-any.whl`.

## v1.2.0 — reproducible result

- `python -m unittest discover -s tests` → 228 tests, 226 passed, 2 skipped
  (PyTorch/CUDA unavailable on this host).
- `python -m pyflakes gmmr` → clean.
- `python -m memt_stack.matrix_memory --device cpu` → `STANDALONE RUNTIME A/B/C PASSED`.
- `python -m build --wheel` → `gmmr-1.2.0-py3-none-any.whl`.
- `python -m benchmarks --run scan --size-mib 16 --repeats 2` writes JSON under
  `benchmarks/results/`; the first record is committed there.

CUDA numbers below are historical runs from the v1.1.0 host and are not
reproduced by CI. They are kept as evidence, not as a current gate.

## v1.1.0 standalone runtime

On the CPU test host, the full suite collected 211 tests. 210 passed and the
CUDA-only case was skipped. All 11 standalone conformance cases passed in the
CUDA environment, including native overlap and a logical Page larger than the
device pool. The suite covers out-of-order import with complete coverage,
append and resize, sparse changes, mixed Page layouts, hidden candidates,
storage rejection, release of unused packs, corruption checking and conflicts
both before opening an output transaction and at commit.

On the RTX 4060 Laptop GPU with PyTorch 2.0.1+cu118, the standalone API imported
and transformed a 4 GiB float32 matrix under a 1 GiB DevicePool. All 256 output
Pages matched the reference. The earlier Snapshot's first and last Pages were
still readable, the reduction returned `351834057211904.0`, and after closing
the Snapshot, collection released the old 4 GiB pack. The transform reported
exactly 4 GiB of candidate payload writes and 4 GiB of published payload.

The matched 16 MiB affine benchmark used a 64 KiB DevicePool, 64 × 64 logical
Pages, the same dual-slot execution path, exact output verification and five
alternating pairs on this machine. It excludes source import and reference
readback from the reported transform time.

| Storage path | Median transform | Median commit | Backing files after the transform |
|---|---:|---:|---:|
| Per-Page staging and publication | 9.866 s | 3.683 s | 2,048 |
| Packed candidate publication | 2.601 s | 0.058 s | 2 |

Both paths stayed within 64 KiB in the DevicePool. The packed path achieved
3.79× the logical throughput on this workload. The benchmark measures the
storage and publication path under the same GPU configuration.

## v1.0.0 baseline

## Windows CUDA validation

The hardware checks ran on an NVIDIA GeForce RTX 4060 Laptop GPU with driver
610.91 in WDDM mode, PyTorch 2.0.1+cu118 and CUDA 11.8. The CUDA driver reported
one asynchronous copy engine. The independent copy-engine control overlapped
each copy direction with a kernel and recorded zero simultaneous three-way
overlap.

The 16 MiB float32 affine case used a 2048 × 2048 matrix, 64 × 64 Pages and
the same 64 KiB DevicePool capacity for both executors. Each run used a fresh
Runtime, checked exact output and moved 16 MiB in each direction. Timings
include transform, transaction staging and Manifest commit. They exclude
source creation and reference output comparison. The three unprofiled pairs
alternated execution order.

| Executor | 3 unprofiled times (s) | Median (s) | Logical throughput (MiB/s) | Live DevicePool peak in the final run |
|---|---|---:|---:|---:|
| Sequential | 10.140, 8.324, 8.937 | 8.937 | 1.79 | 48 KiB |
| Two-slot | 10.316, 10.386, 8.832 | 10.316 | 1.55 | 64 KiB |

The median throughput ratio was 0.866× on this configuration. The two-slot
run had a 64 KiB pinned staging capacity. The trace recorded distinct
H2D/compute/D2H streams and zero copy/compute timestamp intersection for
this small-Tile affine workload. The GPU kernels themselves totaled roughly
2 ms across the 1,024 Tiles.

The separate diagnostic inserted a longer synthetic kernel at the start of
each Tile. Before the submission-order fix, the three streams showed zero
device overlap with this diagnostic. Queuing the next upload before the prior
readback produced approximately 0.442 ms of H2D/compute overlap and 0.368 ms of
D2H/compute overlap across 64 Tiles. The sequential diagnostic recorded zero
overlap and the dual-slot diagnostic recorded zero three-way overlap. These
are intersections of CUPTI device timestamps, with exact H2D and D2H byte
totals checked for each range.

The current regression suite includes the v0.9.1 correctness checks for both
executors, the copy submission order, H2D Event-recording failure, and D2H
wait recovery. Mixed-dtype workspace and Event/transaction cleanup remain
part of the same bounded execution path.

Reproduce the unprofiled benchmark on CUDA:

```powershell
python -m tests.execution.examples.overlapped_streaming_cuda --repeats 3
```

Reproduce the device trace in Windows x64 with the CUDA 12.6 CUPTI DLL:

```powershell
$cupti = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\extras\CUPTI\lib64\cupti64_2024.3.2.dll'
python -m tests.execution.examples.overlapped_streaming_cuda --cupti-dll $cupti --trace-output cuda-device-trace.json
```

## Original CPU-only submission

## Environment

- Python: 3.13.5
- NumPy: installed
- PyTorch: 2.10.0+cpu
- CUDA availability: false
- CUDA device count: 0
- CPU device backend: `BytearrayDeviceBackend`
- CPU staging backend: fixed bytearray slots

## Results

| Check | Result |
|---|---|
| Python compile check | PASS |
| Full regression suite | PASS — 177 tests |
| A/B/C quickstart | PASS |
| Bounded working-set example | PASS |
| Page lifecycle example | PASS |
| DevicePool example | PASS |
| DeviceLease example | PASS |
| Page residency example | PASS |
| Sequential streaming CPU example | PASS |
| Overlapped streaming CPU example | PASS |
| CUDA overlapped example | SKIP — CUDA unavailable |
| Wheel build | PASS — `gmmr-1.0.0-py3-none-any.whl` |
| Wheel isolated install | PASS |
| ZIP extracted regression suite | PASS — 177 tests |
| ZIP extracted CPU overlap/sequential examples | PASS |
| ZIP archive cleanliness | PASS — 59 files; no build, egg-info, bytecode, temp or log artifacts |

## Step 4 coverage

- fixed-size H2D and D2H staging slots;
- PageResidency replica remains `UPLOADING` until its manually controlled upload Event completes, then transitions to `VALID`;
- PageResidency upload staging remains leased until that Event completes;
- DevicePool lease keeps D2H staging strongly referenced until all tracked Events complete;
- bounded staging slot acquisition/release and reuse;
- DeviceLease asynchronous H2D/D2H API round-trip on synchronous test backend;
- AccessPlan two-slot input residency and DevicePool capacity accounting;
- early rejection when the pool fits one slot but not two;
- unary and two-input overlapped-map output correctness;
- source-equals-destination COW and old Snapshot stability;
- tile failure rollback without partially publishing destination Manifest;
- DevicePool allocation and PageResidency budgets remain bounded;
- no active DeviceLease or deferred allocation remains after successful/failing CPU tests.

## What CPU results establish

The CPU reference backend validates pipeline scheduling, bounded slot ownership,
Event API wiring, DevicePool allocation accounting, COW publication, rollback,
and cleanup. It does not emulate CUDA scheduling.

## What remains unverified

The current environment is CPU-only. The following have NOT been verified on
real GPU hardware:

- pinned Host allocation and lifetime on the actual CUDA runtime;
- non-blocking H2D/D2H behavior;
- independent CUDA Stream scheduling;
- Event dependencies across the three streams;
- physical overlap of H2D, compute and D2H;
- numerical correctness of the pipeline under real asynchronous execution;
- measured throughput or speedup;
- total process GPU memory outside DevicePool.

## Hardware validation command

On a CUDA-enabled host:

```bash
python -m pip install -e .
python -m tests.execution.examples.overlapped_streaming_cuda
```

The example compares sequential and overlapped paths on the same matrix shape,
checks exact numerical output, checks DevicePool and PageResidency bounds, and
prints GPU model, PyTorch/CUDA version, elapsed times, speedup, transfer bytes
and staging metrics.

The benchmark uses a 2048 x 2048 float32 matrix (16 MiB), 64 x 64 Pages
(16 KiB each), and a 64 KiB DevicePool. The two-slot minimum is 64 KiB for one
input and one output Page in each slot. This is a hardware validation workload,
not a result measured in the current sandbox.


## Bounded-memory effectiveness (CPU reference)

`python -m benchmarks.effectiveness` measures peak process RSS per
`(engine, size)` point in an isolated child process, so each number belongs to
that run alone and an out-of-memory baseline cannot take the harness down.

```bash
python -m benchmarks.effectiveness --sizes 1024,2048,4096 \
    --engines gmmr,numpy,memmap --device cpu --pool-mib 256 --host-mib 256 \
    --baseline-limit-mib 2048 --out benchmarks/results/effectiveness_cpu.json
```

Windows CPU reference run, float32 matrix with 256 x 256 Pages, workload =
chunked build + affine map, DevicePool 256 MiB, Host budget 256 MiB:

| Logical matrix | gmmr peak RSS | gmmr time | numpy peak RSS | numpy time | memmap peak RSS |
|---:|---:|---:|---:|---:|---:|
| 1 GiB | 440 MiB | 17.8 s | 1061 MiB | 0.46 s | 1318 MiB |
| 2 GiB | 459 MiB | 38.4 s | 2062 MiB | 1.00 s | 2319 MiB |
| 4 GiB | 496 MiB | 78.8 s | skipped | — | skipped |

What this supports: peak RSS moves by 56 MiB while the logical matrix grows 4x,
the DevicePool peak stays exactly at its 256 MiB budget, and the Host peak stays
inside its budget. It does **not** support throughput parity: the CPU reference
path is about 30x slower than one vectorised NumPy pass at 1 GiB. `memmap` is
also bounded in principle, but its mapped pages are reclaimable file cache, so
its working set tracks the matrix size; it also offers none of the versioning or
transaction guarantees. GPU figures belong to the standalone end-to-end result,
not to this table.


## Final package hashes

Wheel SHA-256:

`df95edce941ee17670707178336217f2e69ba1db6c29230d55cef9eaf229b770`

The final source ZIP was extracted into a clean directory and its full 177-test
suite and CPU overlap/sequential examples were rerun successfully.
