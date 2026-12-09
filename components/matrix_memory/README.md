# GMMR v2.0.1 — Generic Matrix Memory Runtime

> 本目录保留 GMMR 的组件文档、基准与历史说明。运行时代码已并入统一发行版，
> 导入路径为 `memt_stack.matrix_memory`，安装与测试请从仓库根目录执行。

GMMR is an algorithm-independent management/runtime layer for matrix-shaped
memory state. It separates logical matrix and Page semantics from physical
Host/HBM storage, immutable versions, transactions, residency and bounded GPU
execution.

**Version:** 2.0.1 · **License:** Apache-2.0 · [English](README.en.md) ·
[Specification](docs/spec/v2.0/MatrixMemory_Specification_v2.0.md) ·
[Roadmap](docs/ROADMAP.md)

**Current release:** generic matrix CPU reference runtime + bounded Host backing
+ fixed-capacity DevicePool + DeviceLease/Event lifetime + PageVersion device
residency + sequential streaming + bounded two-slot overlapped map/update,
hardened for public use: single-sourced version, packaged entry point, CI,
verification cache, `Runtime.metrics()` and `python -m benchmarks`. v1.4 adds
opt-in crash-durable storage and recovery, multi-object group commits,
`TransferBatch` coalescing, `Transaction.relayout`, pack compaction and halo
dependency operators. v1.5 adds bounded gather/sparse/append stream helpers and
the `memt_stack.matrix_memory.adapters` SPI with a conformance suite. **v2.0 freezes the public API**:
`docs/api_surface_v2.0.txt` is the single source of truth (54 Stable `gmmr`
names + 15 Stable adapter names + 36 Experimental), enforced by a contract test,
and the specification is merged to
[v2.0](docs/spec/v2.0/MatrixMemory_Specification_v2.0.md). Breaking changes are listed in
[the migration guide](docs/guides/migrating-to-2.0.md).

```bash
# 在仓库根目录执行
python -m pip install -e .
python -m memt_stack.matrix_memory --device cpu
```

Use `python -m memt_stack.matrix_memory --device cuda:0` with CUDA-enabled PyTorch for GPU execution.
The command exercises overwrite, append, dense and sparse updates, an old
Snapshot, and reduction through the installed package.

```python
import numpy as np
from memt_stack.matrix_memory import AffineOperation, Runtime

with Runtime.open() as runtime:
    state = runtime.create_matrix(np.arange(16, dtype=np.float32).reshape(4, 4))
    with state.snapshot() as before:
        result = runtime.map(AffineOperation(2, 1), state, destination=state)
        total = runtime.reduce(state).value
        previous_values = state.read(snapshot=before)
    print(total, result.report.commit_seconds)
```

`Runtime.open()` owns the DevicePool and uses automatic planning and packed
publication. The low-level Runtime constructor and the explicit executors
remain available for reproducible reference comparisons. See
[the running system](docs/standalone.md), [the architecture](docs/runtime-design.md)
and [the glossary](docs/glossary.md).

## 1. Current capabilities

| Layer | Capability | Status |
|---|---|---|
| Logical matrix | Rank-N descriptors, layout metadata, logical Page/Tiling and Region resolver | Implemented |
| Versioning | PageVersion, PageMap, SegmentVersion, Manifest and Snapshot | Implemented |
| Updates | COW transactions, overwrite, append, dense Region and sparse writes | Implemented |
| CPU storage | Immutable DiskStore backing, bounded Host PageCache and staging workspace | Implemented |
| Page lifetime | PageLease, pending publication, Snapshot-aware GC and deferred reclamation | Implemented |
| Device allocation | Fixed-capacity DevicePool, aligned suballocation and generation checks | Implemented |
| Device lifetime | DeviceLease, multi-Stream Events and deferred release | Implemented |
| Page residency | PageVersion-to-DeviceBuffer mapping, bounded device LRU, sync/async upload and readback | CPU and CUDA validated |
| Sequential streaming | Single-Stream page-wise map/reduce and atomic transaction publication | CPU and CUDA validated |
| Overlapped streaming | Pinned staging, H2D/compute/D2H streams and bounded two-slot map pipeline | CPU and CUDA validated with workload-dependent overlap |
| Algorithm adapter | Reference adapter and experimental dynamic update SPI | Implemented; MemT integration is maintained separately and requires its own CUDA acceptance |

## 2. Install and run CPU reference tests

```bash
python -m pip install -e '.[dev]'
python -m pytest -q tests
```

Examples (runnable scripts live next to the tests of the same layer):

```bash
python -m tests.core.examples.abcs_quickstart
python -m tests.core.examples.bounded_working_set
python -m tests.core.examples.page_lifecycle
python -m tests.device.examples.device_pool
python -m tests.device.examples.device_lease
python -m tests.device.examples.page_residency
python -m tests.execution.examples.sequential_streaming
python -m tests.execution.examples.overlapped_streaming
```

`BytearrayDeviceBackend` and `ManualDeviceEvent` are deterministic CPU test
primitives. They do not simulate CUDA execution, pinned memory, bandwidth or
physical transfer/compute overlap.

## 3. Sequential streaming

`StreamingExecutor` remains the correctness baseline. It processes one logical
Page at a time, runs one operation, waits for completion, writes output to
disk-backed transaction staging and atomically publishes the new Manifest.

```python
from memt_stack.matrix_memory import StreamingExecutor, AffineOperation, SumReducer

with StreamingExecutor(runtime) as executor:
    transformed = executor.transform(
        source, AffineOperation(scale=2.0, bias=1.0)
    )
    total = executor.reduce(source, SumReducer()).value
```

## 4. Overlapped streaming

`OverlappedStreamingExecutor` adds a fixed two-slot pipeline:

- H2D copy Stream uploads the next Page from pinned Host staging;
- compute Stream waits on the upload Event and processes the current Page;
- D2H copy Stream waits on the compute Event and copies the previous output;
- the CPU commits each completed output tile to disk-backed transaction staging;
- all output Pages become visible in one Manifest commit.

```python
from memt_stack.matrix_memory import OverlappedStreamingExecutor, AffineOperation

with OverlappedStreamingExecutor(runtime) as executor:
    result = executor.transform(
        source, AffineOperation(scale=0.75, bias=-1.5)
    )

print(result.report.overlap_enabled)
print(result.report.pipeline_depth)
print(result.report.pinned_staging_capacity_bytes)  # zero on CPU test backend
print(result.report.host_staging_capacity_bytes)
```

The pipeline depth is fixed at two. Preflight planning reserves enough
DevicePool and PageResidency capacity for two simultaneous tile contexts.
Pinned Host staging has a separate fixed byte capacity.

The overlapped executor supports page-local unary and aligned multi-input
map/update operations. `reduce()` deliberately falls back to the proven v0.9
sequential reducer path. Global dependencies, halo/neighbor access, arbitrary
gathers, streaming append and sparse update plans are not automatically made
streamable.

## 5. CUDA hardware validation

Install CUDA-enabled PyTorch and run on a working NVIDIA GPU:

```bash
python -m tests.device.examples.device_lease_cuda
python -m tests.device.examples.page_residency_cuda
python -m tests.execution.examples.overlapped_streaming_cuda
python -m tests.execution.examples.standalone_cuda_4gib
```

The overlapped CUDA example compares sequential and overlapped execution,
checks exact output and prints timings and resource metrics. It is a reproducible
benchmark, not a promise that overlap wins for every matrix shape.

Use `--repeats 3` for alternating-order timing comparisons. The RTX 4060
Laptop GPU results and the CUPTI device-timeline reproduction command are in
[VALIDATION.md](VALIDATION.md).

## 6. Memory accounting

The DevicePool report covers GMMR-managed device suballocations only. It does
not include CUDA context, model weights, unrelated application allocations or
unaccounted allocations created inside custom operations.

The pinned staging budget is reported separately. Custom operations must write
into the supplied output view and use only the declared `workspace_bytes`;
unaccounted full-tile GPU temporaries invalidate the bounded-pool guarantee.

## 7. Project records

- [`docs/spec/v2.0/MatrixMemory_Specification_v2.0.md`](docs/spec/v2.0/MatrixMemory_Specification_v2.0.md) — normative contract: invariants, public API, budgets, concurrency and persistence boundary.
- [`docs/spec/v2.0/Acceptance_Matrix.md`](docs/spec/v2.0/Acceptance_Matrix.md) — capability → implementation → test → milestone mapping.
- [`docs/api_surface_v2.0.txt`](docs/api_surface_v2.0.txt) — frozen public API surface (Stable / Experimental) enforced by a contract test.
- [`docs/guides/migrating-to-2.0.md`](docs/guides/migrating-to-2.0.md) — every breaking change with before/after code.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — milestones M0–M8, completion criteria and known limits.
- [`docs/glossary.md`](docs/glossary.md) — terminology used across the specification and API.
- [`VALIDATION.md`](VALIDATION.md) — reproducible tests and validation boundaries.
- [`CHANGELOG.md`](CHANGELOG.md) — release history.

## 8. Repository layout

只保留四类内容：**代码**、**测试**、**文档**、**发布元数据**。构建产物（`build/`、`dist/`、`site/`、`*.egg-info/`、`__pycache__/`）一律不入库。

| 路径 | 是什么 | 谁需要看 |
|---|---|---|
| `gmmr/` | 库本体（运行时、存储、事务、流式执行、持久化、适配器 SPI） | 用户、贡献者 |
| `tests/` | 单一测试目录：按 `gmmr` 分层（`core/`、`storage/`、`execution/`、`device/`、`adapters/`），每层 `test_*.py` 断言 + `examples/` 可运行示例；根目录 3 个跨层用例。共 335 个用例（1 个按平台跳过） | 贡献者、新用户 |
| `benchmarks/` | `python -m benchmarks`（scan/map/reduce）+ `standalone_e2e`（大矩阵端到端）+ `effectiveness`（峰值内存 vs numpy/memmap 基线）与结果 JSON | 评估者、论文实验 |
| `docs/` | 全部对外文档，见下表 | 所有人 |
| `.github/workflows/ci.yml` | 测试矩阵（2 OS × Python 3.10–3.13）+ lint + docs + build + smoke | 维护者 |
| `README.md` / `README.en.md` | 主入口：安装、快速开始、能力与边界 | 新用户 |
| `CHANGELOG.md` | 每个版本的变更与破坏性说明 | 升级者 |
| `VALIDATION.md` | 实测记录与“哪些结论没有验证”的边界声明 | 评估者、审稿人 |
| `CONTRIBUTING.md` / `CODE_OF_CONDUCT.md` / `SECURITY.md` | 协作与安全问题报告 | 外部贡献者 |
| `CITATION.cff` | 学术引用信息 | 论文作者 |
| `pyproject.toml` / `mkdocs.yml` / `.gitignore` / `.editorconfig` / `.gitattributes` / `LICENSE` / `NOTICE` | 构建、文档、仓库配置与法务 | 维护者 |

`docs/` 内部只有 9 个页面，各有唯一职责：

| 文件 | 职责 |
|---|---|
| `index.md` | 文档站首页：定位与边界 |
| `api.md` | API 参考（由 docstring 生成，Stable 名字必须全覆盖） |
| `glossary.md` | 术语表 |
| `runtime-design.md` | 运行时设计说明（Page、版本、提交、扫描） |
| `standalone.md` | 独立运行时用法 |
| `spec/v2.0/MatrixMemory_Specification_v2.0.md` | **契约正文**：不变量、API 分级、预算、并发、持久化 |
| `spec/v2.0/Acceptance_Matrix.md` | 77 行能力验收矩阵 |
| `guides/migrating-to-2.0.md` | 1.x → 2.0 迁移 |
| `ROADMAP.md` | 里程碑、完成定义、已知限制 |

判断标准：如果一份文档不能回答“这是契约、用法、还是记录”，它就不该存在。

## 8. Current boundary

v1.0 provides a hardware-validated two-slot pipeline for page-local map/update.
The device trace confirms copy/compute overlap under a diagnostic longer
kernel. See [VALIDATION.md](VALIDATION.md) for the separate end-to-end affine
benchmark. Reduction uses the sequential path by contract (v2.0 §6.7). The
generic matrix runtime is not yet integrated with MemT or another production
memory algorithm; the SPI and its conformance suite are the integration point.
