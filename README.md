# memt-stack

MemT 会话记忆栈的统一仓库。四个功能模块现在属于**同一个 Python 发行版** `memt-stack`
（导入命名空间 `memt_stack`），不再分别安装三个独立包。

> **关于 GMMR：** GMMR 是 Generic Matrix Memory Runtime 的历史缩写，指算法无关的矩阵内存
> 运行时。模块与目录现统一命名为 `matrix_memory`；代码中部分类名、配置参数和实验脚本仍保留
> `GMMR` / `gmmr` 前缀，用于兼容既有 API 与 checkpoint 配置，不代表另一个独立包。

## 模块与依赖方向

```
memt_stack.matrix_memory  ←  memt_stack.snapshot_store  ←  memt_stack.inference  ←  sglang==0.5.16 (+patches)
                                              ↑
                                      实验脚本 / 基线工具
memt_stack.training 依赖 memt_stack.inference
```

| 模块 | 用途 |
|---|---|
| `memt_stack.matrix_memory` | 矩阵内存运行时（历史名 GMMR，Generic Matrix Memory Runtime）2.0.1：算法无关的矩阵状态管理、分页、版本与流式执行 |
| `memt_stack.snapshot_store` | 基于 matrix-memory group 的崩溃安全快照存储（原 `gmmr-store`） |
| `memt_stack.inference` | MemT 在 SGLang 0.5.16 上的会话记忆运行时与客户端（原 `memt_sglang`） |
| `memt_stack.training` | 训练、导出与评测流程（原 `memt_training`） |
| `memt_stack.dashboard` | 只读观测看板（FastAPI）：指标采集、会话视图、透明代理时间线 |
| `memt_stack.state_service` | 多用户状态控制面 P0（FastAPI + SQLite）：用户、会话、租约、事务、快照目录 |

## 目录

```
src/memt_stack/         统一 Python 包（matrix_memory / snapshot_store / inference / training /
                        dashboard / state_service）
tests/                  各模块单元测试（dashboard 在 tests/dashboard）
components/matrix_memory/        GMMR 的组件文档、基准与历史说明（不参与打包）
memt/
  inference/            启动脚本、tools（含 experiments/）、examples、patches
  training/             训练 CLI 入口脚本
  configs/              locomo、personamem、client_profiles 等
  docs/                 设计、定位、基线、记忆保留、实验图表
  assets/               README 图片
third_party/sglang/     SGLang 0.5.16 参考源码（本地副本，不入库）
scripts/                安装、补丁与 dev-up 脚本
docs/                   架构、设计、流程、模块边界说明
LICENSES/               PolyForm、Apache-2.0、MIT 许可证汇总
```

## 快速开始

```bash
make install          # 使用 workspace venv（默认 ../.venv-memt）安装 memt-stack[dev,client]
make test             # 各模块单测（含 dashboard / state_service）
make lint             # ruff
make dev-up           # 启动本地推理服务（默认 30362）
make dashboard        # 启动观测看板（默认 8099，代理 30362）
make state-service    # 启动多用户状态控制面（默认 8098）
```

服务端（需要 GPU 与 SGLang）：

```bash
make install-server
git clone https://github.com/sgl-project/sglang third_party/sglang
git -C third_party/sglang checkout fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1
make apply-patches
```

统一入口与客户端：

```bash
memt-stack matrix-memory --device cpu       # 运行时自检
memt-stack serve --model-path /models/MemT-1.0-Nano
memt-stack client --tokenizer /models/MemT-1.0-Nano --model memt-nano
memt-stack train --check
memt-stack deploy --run-root memt/outputs
```

等价的模块入口仍然保留：

```bash
python -m memt_stack.matrix_memory --device cpu
python -m memt_stack.inference.launch --model-path /models/MemT-1.0-Nano
python -m memt_stack.inference.client --tokenizer /models/MemT-1.0-Nano --model memt-nano
```

模型与数据集路径通过环境变量提供，不写入仓库：`MEMT_MODEL_ROOT`（checkpoint 根目录）、
`MEMT_PYTHON`（启动脚本使用的解释器）。数据集默认位于 `memt/data/`，不入库。

会话快照默认写单个 safetensors 文件。设置
`MEMT_STATE_BACKEND=memt_stack.matrix_memory` 后，同一份记忆还会写入
`<state-directory>/memt_stack.matrix_memory/rank-<n>/` 的崩溃安全副本；读取时优先使用
副本，副本缺失时回退到 safetensors 文件并自动回填。

## 从旧结构迁移

旧路径与新导入的对应关系：

| 旧导入 | 新导入 |
|---|---|
| `import gmmr` | `import memt_stack.matrix_memory` |
| `import gmmr_store` | `import memt_stack.snapshot_store` |
| `import memt_sglang` | `import memt_stack.inference` |
| `import memt_training` | `import memt_stack.training` |

旧子发行版（`gmmr`、`gmmr-store`、`memt-sglang`）已移除，不提供兼容 shim。

## 来源与版本

| 目录 | 来源 | 版本/提交 |
|---|---|---|
| `src/memt_stack/matrix_memory` | `gmmr-r6.4-unified-delivery` | 分支 `research/r6.4-unified-delivery` @ `fa4101d`（gmmr 2.0.1，R6.6 candidate） |
| `src/memt_stack/inference`、`src/memt_stack/training`、`memt/configs` | `MemT-1.0` | 分支 `integration/gmmr-r6.4-update` @ `ad1973c` + 该工作区未提交改动 |
| `memt/docs`、`memt/inference/tools/experiments` | `infra/MemT-1.0`（实验线） | `37b9602` 线上的实验脚本、文档与图表 |
| `third_party/sglang` | `infra/sglang` | SGLang 0.5.16 参考源码，本地副本 |

## 已知差异

- 本仓库使用全新单次历史（分支 `unified`），未继承旧仓库的提交历史；旧目录保持不变，可随时对照。
- 实验脚本（E1–E8、P1、baselines）来自 infra 实验线，接口以该线为准；在统一推理线上运行前需要做兼容性验证。
- 训练测试中用于“算法未改动”的对照会从 git HEAD 的旧 `memt/inference/memt_sglang/...` 路径读取原始文件；这是有意的迁移前基准。
- 训练与评分依赖外部 `OmniMemEval`；该仓库缺失时相关测试会显式跳过。
- `memt/data/`、实验 `runs/`、`results/`、模型 checkpoint 与 `third_party/sglang` 均未纳入版本控制。
