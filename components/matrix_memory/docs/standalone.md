# GMMR 独立运行时使用说明

从源码目录执行 `python -m pip install .`，或使用同版本 Wheel 安装。安装后在任意目录运行 `python -m memt_stack.matrix_memory --device cpu`。具有 CUDA 版 PyTorch 的环境可运行 `python -m memt_stack.matrix_memory --device cuda:0`，以同一组数据验证变换、归约、追加、更新、提交和旧 Snapshot。

## 操作接口

`Runtime.open(device="auto", budget=...)` 负责设备选择、DevicePool 和临时后备存储。默认设备为可用的 CUDA，否则为 CPU 参考后端。显式指定 CUDA 时应准备可用设备。返回的 Runtime 可作为上下文管理器使用。

| 调用 | 行为 |
|---|---|
| `create_matrix(data)` | 根据 dtype、形状和预算选择逻辑 Page，逐页导入 |
| `create_matrix(descriptor, chunks=...)` | 每项为 `(Region, array)` 且恰好覆盖一个逻辑 Page。支持任意到达顺序，检查重复和缺页后一次发布 |
| `map(op, *sources, destination=None)` | 默认生成一个新矩阵。指定 `destination` 时提交一次 COW 更新 |
| `map(..., execution="auto", tile_shape=...)` | 对齐页可自动使用双槽。内置仿射和加法的区域路径支持分割大 Page、合并多个 Page、对不同分页布局的输入计算 |
| `execute_update(handle, operator, sources=(), options=...)` | 实验性动态更新 SPI，Runtime 管理事务和版本；支持 FIFO/VABP/VE-VABP 与单/双槽 |
| `reduce(source)` | 返回值和报告。整数求和精确，浮点采用 float64 部分和。改变归约分块时应使用浮点误差标准比较 |
| `handle.begin_transaction()` | 在同一事务中执行 `overwrite`、`append`、`resize`、`write` 或 `write_sparse`，通过 `commit()` 发布 |
| `handle.snapshot()` | 固定一个已发布版本。旧版本通过 `read(region=..., snapshot=...)` 或 `iter_pages(snapshot=...)` 读取 |
| `runtime.delete_matrix(handle)` | 删除对象的当前根。仍被 Snapshot 或 Lease 引用的数据继续有效 |

例如，扩容后只更新两个坐标：

```python
from memt_stack.matrix_memory import Runtime
import numpy as np

with Runtime.open(device="cpu") as runtime:
    matrix = runtime.create_matrix(np.zeros((4, 4), dtype=np.float32))
    with matrix.begin_transaction() as update:
        update.resize((6, 4), fill_value=-1)
        update.write_sparse([[4, 0], [5, 2]], [7, 9])
        receipt = update.commit()
    print(receipt.generation, runtime.reduce(matrix).value)
```

## 执行和预算边界

- 候选内容按事务写入区段，发布直接引用这些偏移和校验值。反复改写同一个候选 Page 可以产生中间区段，最终只有最后一个内容版本被发布。含有活跃 Page 的文件保留到最后一次引用释放。
- 逻辑 Page 可以大于 DevicePool。若使用子页路径，Region 的输入按切片读入，输出按完整候选 Page 在有界 Host 窗口内完成组装。当前区域计算走顺序 Stream，对齐完整 Page 走已验证的双槽执行器。
- DevicePool、pinned staging、Host PageCache 和操作临时窗口分别检查预算。读出整矩阵可能超过 Host 窗口，此时应按 Region 或 Page 迭代。调用方已有或持有的数组以及 CUDA 上下文属于进程外部开销。
- 本地后备存储预算包含已发布数据和候选区段。运行时在容量压力下尝试回收不可达版本。元数据当前保存在内存，达到条目预算时拒绝新增工作。
- 发布范围为同一进程内的单个矩阵。锁内获取多输入 Snapshot 并保存目标基准版本。发布前发现版本竞争时返回冲突，已经发布后的清理异常记录在 `cleanup_errors`。

## 与参考设计的关系

执行规范和原型规范用于落实 Region 绑定、显式预算、Lease、事务和 A/B/C 验收。完整需求备份用于核对独立库边界与访问合同。MemT、ANMR、多用户工作记录和存储综述用于区分矩阵版本管理、物理驻留和具体记忆算法。当前接口通过内置矩阵操作独立使用，任意依赖图和多租户部署属于后续扩展。可选持久化支持单写者目录的关闭后重启恢复，不支持多个进程同时写入。

## 复验

```powershell
python -m pip install -e '.[dev]'
python -m pytest -q tests
python -m tests.execution.examples.standalone_cuda_4gib
python -m tests.storage.examples.benchmark_packed_publish --repeats 5
```

4 GiB 检查会在系统临时目录创建原始输入和结果两份后备数据。需要预留超过 8 GiB 的可用磁盘空间，以及能容纳 1 GiB DevicePool 的 CUDA 设备。
