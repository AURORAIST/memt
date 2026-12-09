# 本机 GPU 基线运行记录

2026-12-09，分支 `research/r6.4-unified-delivery`，提交
`fa4101d8c294612961d3e0fab36cdd8f18b3cfa7`。原分支的已跟踪源码未修改。

复用仓库根目录的 `.venv/bin/python`，未安装或替换依赖。
Python 3.11.18，NumPy 2.3.5，PyTorch 2.11.0+cu130，CUDA 13.0，
NVIDIA GeForce RTX 5090。运行时确认 `memt_stack.matrix_memory.__file__` 指向当前新目录。

## 已执行的结果

| 验证 | 结果 |
| --- | --- |
| `python -m memt_stack.matrix_memory --device cuda:0` | `STANDALONE RUNTIME A/B/C PASSED` |
| 全量 `pytest tests` | 803 passed，1 skipped，321 subtests passed |
| Pipeline / Candidate 专项 | 12 passed，无跳过；包括真实 CUDA Event、数值、故障回滚、adoption 原分配复用及 Lease 清理检查 |
| 4 GiB 矩阵 / 1 GiB DevicePool | PASSED；4096 tiles，池峰值 1 GiB，采样、归约及 Snapshot 检查通过 |
| FIFO / VABP × 串行 / 双槽 | cyclic、unique 各四种模式通过；每种模式一次预热、一次测量，每次完整验证 64 个输出页 |

唯一跳过的测试要求 CPU-only 环境；CUDA 可用时按设计跳过。
全量测试主要包含 CPU 参考测试，不能将 803 项全部视为 CUDA 测试。

4 GiB 示例使用 `--page-side 512`。原默认 `256×256` 页在该规模触发
`ResourceBudgetExceeded: matrix Page metadata exceeds the runtime entry budget`，
异常退出时又报告未释放的 Snapshot。保留原始日志
`local-runs/2026-12-09-rtx5090/standalone_4gib_page256_failed.log`；
通过已有 CLI 参数减少页数后跑通，未修改 Runtime 或基准源码。

GPU 同时运行其他任务，本次 VABP 使用 `--smoke`，用于验证执行和数值；
计时不作为独占 GPU 的正式性能结论。

## 复跑

```bash
cd components/matrix_memory
./run_gpu_baseline.sh
```

脚本已完整执行通过。可传第一个参数指定输出目录；默认新建带时间的目录。
可用 `GMMR_PYTHON=/absolute/path/to/python` 指定其他已有环境。

本次完整日志、环境、JUnit、结果 JSON 及 VABP 原始样本位于
`local-runs/2026-12-09-rtx5090/`，汇总见其中的 `summary.json`。
