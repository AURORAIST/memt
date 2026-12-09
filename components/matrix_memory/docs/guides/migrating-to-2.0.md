# Migrating to 2.0

2.0.0 是 GMMR 第一次也是唯一一次允许破坏性变更的发布。本文列出**全部**破坏性变更；
除此之外没有别的变化，也没有引入兼容别名层。规范依据见
[`MatrixMemory_Specification_v2.0.md`](../spec/v2.0/MatrixMemory_Specification_v2.0.md) §15。

## 1. 四个名字不再从包根导出

**影响：** `from memt_stack.matrix_memory import PageInfo` / `PageFragment` / `PageResolver` / `ObjectRecord` 会抛 `ImportError`；
`memt_stack.matrix_memory.PageInfo` 这类属性访问抛 `AttributeError`。

**为什么：** 这四个是纯内部辅助类型，不出现在任何 Stable 或 Experimental 签名里。其中 `PageResolver`
返回的 `PageInfo`/`PageFragment` 从未被公开接口使用——`MemoryHandle.iter_pages()` 直接产出
`(Region, payload)`。

```python
# 1.x
from memt_stack.matrix_memory import PageInfo, PageResolver, ObjectRecord

# 2.0
from memt_stack.matrix_memory.core.page_resolver import PageInfo, PageFragment, PageResolver
from memt_stack.matrix_memory.storage.metadata_store import ObjectRecord
```

**数值影响：** 无。

## 2. 稳定性分级重排

**影响：** 1.x 只有 v1.2 时期的分级表，M4–M7 新增的 24 个名字没有登记。若你的代码基于"没登记就是
Experimental"的假设，需要重新核对。

**2.0 的分级（唯一真值：`docs/api_surface_v2.0.txt`）：**

| 级别 | 数量 | 范围 |
|---|---:|---|
| Stable | 54 + 15 | `gmmr` 的 54 个名字，加 `memt_stack.matrix_memory.adapters` 的全部 15 个名字 |
| Experimental | 25 | 设备层、存储内部实现、`PageLifecycleManager`、`GroupStore` |

已升为 Stable 的高频名字：`StorageConfig`、`RecoveryReport`、`GroupHandle`、`GroupTransaction`、
`GroupSnapshot`、`GroupRecord`、`GroupCommitResult`、`TransferBatch`、`TransferEntry`、
`stream_gather`、`SparseStreamWriter`、`AppendStreamWriter`、`PageLease`、`StencilOperation`、
`HaloRegion`、`DependencyInput`，以及全部 12 个错误类型。

**数值影响：** 无。承诺变强，行为不变。

## 3. `memt_stack.matrix_memory.adapters` 由 Experimental 升为 Stable

**影响：** 无破坏。适配器 SPI 的 15 个公开名字（契约四件套、`ReferenceAdapter`、`AdapterInfo`、
`ENTRY_POINT_GROUP`、`load`、`registry`、`ConformanceCheck`、`ConformanceReport`、
`run_conformance`）在 2.x 内不再调整。

**升级前建议：** 自有适配器跑一次一致性套件。

```shell
python -m memt_stack.matrix_memory.adapters.conformance --adapter <your-adapter>
```

## 4. 归约保持顺序（Q9）

**影响：** 用 `OverlappedStreamingExecutor.reduce()` 不再可能获得重叠加速——它在 2.x 内始终走顺序路径，
与 1.x 的行为一致，只是现在**写进了契约**而不是沉默的降级。

**为什么：** 归约返回 host 标量，要真正异步就必须允许乱序合并，而这会改变 float32 输入的最低几位，
与规范 §6.4 的数值策略冲突。

```python
# 期望 reduce 加速：2.0 得不到
result = OverlappedStreamingExecutor(runtime).reduce(handle, SumReducer())

# 需要吞吐时把工作拆开
gathered = memt_stack.matrix_memory.stream_gather(handle, indices)      # 有界 gather
partial = OverlappedStreamingExecutor(runtime).transform(gathered, AddOperation(...))
total = StreamingExecutor(runtime).reduce(partial.handle, SumReducer())  # 归约仍顺序
```

**数值影响：** 无变化（2.0 与 1.5 的归约结果逐位相同）。

## 5. 不构成破坏的变更

- 新增 `➖`（已决定不做）与 `⏳`（`cuda-pending`）两个验收矩阵状态；它们只影响文档。
- 新增冻结清单 `docs/api_surface_v2.0.txt` 与契约测试；只在新符号增删时约束贡献者。
- 规范正文从 v1.2 升到 v2.0，补齐持久化、组提交、数据移动、有界流、适配器五章；v1.2 正文归档到
  git 历史中（仓库只保留当前 v2.0 契约）。

## 6. 自检清单

1. `python -c "import memt_stack.matrix_memory; print(memt_stack.matrix_memory.__version__)"` 输出 `2.0.0`。
2. 搜索代码里的 `from memt_stack.matrix_memory import (.*PageInfo|PageFragment|PageResolver|ObjectRecord)`。
3. 若使用适配器，跑一次 `python -m memt_stack.matrix_memory.adapters.conformance --adapter <name>`。
4. 若依赖 reduce 的加速假设，按 §4 改写。
5. 用 `docs/api_surface_v2.0.txt` 核对实际用到的名字的分级。
