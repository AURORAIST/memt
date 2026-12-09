# memt-stack

MemT 会话记忆栈的统一仓库：GMMR 存储运行时、MemT 推理层与训练代码、实验与基线
工具放在同一棵树里，通过一个虚拟环境、一套命令统一安装与验证。

## 组件与依赖方向

```
gmmr  ←  gmmr-store  ←  memt-sglang (memt/inference)  ←  sglang==0.5.16 (+patches)
                              ↑
                       实验脚本 / 基线工具
training 独立于上面三层
```

- `packages/gmmr`：GMMR 2.0.1 运行时（算法无关的矩阵状态管理/流式执行）。
- `packages/gmmr/gmmr_store`：基于 GMMR group 的崩溃安全快照存储（`gmmr-store` 0.1.0）。
- `memt/inference`：`memt-sglang` 0.1.0，MemT 在 SGLang 0.5.16 上的会话记忆管理层。
- `memt/training`：MemT 模型训练、导出与评测流程。
- `memt/docs`、`memt/inference/tools/experiments`：E1–E8/P1 实验、基线与文档。

## 目录

```
packages/gmmr/                  GMMR 仓库（gmmr/ + gmmr_store/ + tests/docs/benchmarks）
memt/
  inference/                    memt_sglang、tests、tools（含 experiments/）、patches
  training/                     训练与评测
  configs/                      locomo、personamem、client_profiles 等
  docs/                         设计、定位、基线、记忆保留、实验图表
  assets/                       README 图片
third_party/sglang/             SGLang 0.5.16 参考源码（本地副本，不入库）
scripts/                        安装与补丁脚本
docs/                           MemT/GMMR 与 SGLang 的边界说明
```

## 快速开始

```bash
make install          # 创建 .venv，editable 安装 gmmr / gmmr-store / memt-sglang
make test             # 三个组件单测
make lint             # ruff
```

服务端（需要 GPU 与 SGLang）：

```bash
make install-server
git clone https://github.com/sgl-project/sglang third_party/sglang
git -C third_party/sglang checkout fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1
make apply-patches
```

模型与数据集路径通过环境变量提供，不写入仓库：`MEMT_MODEL_ROOT`（checkpoint 根目录）、
`MEMT_PYTHON`（启动脚本使用的解释器）。数据集默认位于 `data/`，不入库。

## 来源与版本

| 目录 | 来源 | 版本/提交 |
|---|---|---|
| `packages/gmmr` | `gmmr-r6.4-unified-delivery` | 分支 `research/r6.4-unified-delivery` @ `fa4101d`（gmmr 2.0.1，R6.6 candidate） |
| `memt/inference`、`memt/training`、`memt/configs` | `MemT-1.0` | 分支 `integration/gmmr-r6.4-update` @ `ad1973c` + 该工作区未提交改动 |
| `memt/docs`、`memt/inference/tools/experiments` | `infra/MemT-1.0`（实验线） | `37b9602` 线上的实验脚本、文档与图表 |
| `third_party/sglang` | `infra/sglang` | SGLang 0.5.16 参考源码，本地副本 |

## 已知差异

- 本仓库使用全新单次历史（分支 `unified`），未继承三个旧仓库的提交历史；旧目录保持不变，可随时对照。
- 实验脚本（E1–E8、P1、baselines）来自 infra 实验线，接口以该线为准；在 `integration` 推理线上运行前需要做兼容性验证。
- `data/`、实验 `runs/`、`results/`、模型 checkpoint 与 `third_party/sglang` 均未纳入版本控制。
