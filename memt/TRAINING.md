# MemT 单卡 5090 实验流程

项目代码、配置、数据和结果集中在当前 MemT 仓库：

```text
MemT-1.0/
├── inference/       原生模型、服务端与客户端
├── training/        训练、数据适配及评测衔接
├── configs/         公共参数、PersonaMem-v2、LoCoMo 配置
├── data/            数据集
├── outputs/         所有实验的权重、日志、回答及评分
├── run.sh           统一入口
└── TRAINING.md      训练与评测使用说明
```

预训练权重 `../models/`、Python 环境 `../.venv/` 和公开评分源码 `../OmniMemEval/` 作为共享依赖保留。`README_zh.md` 保留原项目说明。工作区旧 `run_memt.sh` 仅转发到这里的 `run.sh`。

默认数据集为 **PersonaMem-v2**。一条命令完成：数据准备 → 训练前原生推理 → 训练记忆模块 → 训练后原生推理 → 公开评分 → 保存统一报告。LoCoMo 保留为可切换配置。

模型为 **Qwen3.5-0.8B 文本骨干 + MemT 记忆模块**：冻结预训练骨干，只训练六个全注意力层上的记忆参数，约 7237 万个。未使用 Nano 权重。服务通过原仓库的 `memt_stack.inference.launch` 启动，使用 SGLang 和原 `NativeClient` / `MemTSession` 接口。

单卡适配补充稠密 Qwen3.5 模型注册、构造和训练编排；记忆计算沿用作者公开的 `MemTMemory.forward`，来源及校验值见 `src/memt_stack/training/vendor/memt_nano_hf/source.json`。训练循环是明确标注的监督 CE 适配，**不代表论文完整训练配方或 Nano 复现**。

## 开始运行

```bash
cd memt
bash run.sh --prepare-data  # 仅下载缺少的数据并生成清单
bash run.sh --check         # 检查数据、模型、配置及评分依赖
bash run.sh                 # 完整训练与评测流程；也会自动准备数据
```

使用上一级目录的现有 `../.venv`：Python 3.11、PyTorch 2.11 / CUDA 13、SGLang 0.5.16。5090 默认使用 BF16、Triton 和单卡，关闭不适用的图执行路径，无需重新下载模型。

相同代码、参数和数据再次运行，会校验并复用已经完成的推理、训练和评分。改变训练参数后会生成新实验目录，展开后的参数保存在该目录的 `config.json`。`--check` 不覆盖已完成实验的统一报告。同一张卡上的实验请顺序运行，临时评测端口默认为 31000。

## 数据在哪里

本地目录：`../data/personamem_v2/`（仓库根目录下，不入库）。

来源：[bowen-upenn/PersonaMem-v2](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2)，固定版本 `ed956dea41521fc4499acbc63f966e0fd3c053ba`。已下载三个文本 CSV、公开说明及全部可用 32k 历史文件，源文件约 542 MiB；未下载 128k 历史和多模态数据。

| 文件 | 内容 |
| --- | --- |
| `benchmark/text/train.csv` | 原始训练集，18,549 道题、800 个用户 |
| `benchmark/text/val.csv` | 原始验证集，2,061 道题、735 个用户 |
| `benchmark/text/benchmark.csv` | 原始测试集，5,000 道题、200 个用户 |
| `data/chat_history_32k/*.json` | 各用户有序的多轮对话轨迹 |
| `source.json` | 下载来源和固定版本 |
| `prepared-manifest.json` | 当前所选用户、题数、文件哈希及过滤记录 |

原始 CSV 实际存在用户重叠：训练/验证交集为 735 个用户，训练/测试和验证/测试均包含用户 `78`，不能直接称为用户隔离的官方划分。适配层保留所有源文件，执行明确记录的 `user_disjoint_subset` 策略：先保留全部官方测试用户，再从验证集选用户，最后从训练集中排除全部测试用户和选中的验证用户。即使只测两个用户，其他官方测试用户也不会进入训练。手动指定冲突的用户 ID 会报错。

训练集中另有 11 条不符合公开四选一格式的记录，默认排除并记录原始行号及原因；源文件不变。设 `data.invalid_record_policy=error` 可改为发现后报错。

查看一位用户的原始轨迹：

```bash
../.venv/bin/python - <<'PY'
import csv, json
from pathlib import Path
root = Path('data/personamem_v2')
with (root / 'benchmark/text/benchmark.csv').open() as f:
    row = next(csv.DictReader(f))
print('用户：', row['persona_id'], '问题：', row['user_query'])
history = json.loads((root / row['chat_history_32k_link']).read_text())
print(json.dumps(history['chat_history'][:4], ensure_ascii=False, indent=2))
PY
```

## 只修改参数即可使用

`configs/base.json` 放公共模型、训练和服务参数；`configs/personamem_v2.json` 放 PersonaMem-v2 默认值；`configs/locomo.json` 放 LoCoMo 专用参数。JSON 的 `extends` 按配置文件位置解析，字典递归合并，列表整体替换；`{project}` 展开为当前 MemT 仓库，`{workspace}` 展开为上一级 RSI 工作区。

可重复使用 `--set`，数值、布尔值、列表及 `null` 按 JSON 类型解析；未知参数名会报错，避免拼写错误被忽略。

```bash
# 改步数和学习率
bash run.sh --set training.steps=300 --set training.learning_rate=0.00005

# 扩大训练和测试规模，形成独立实验
bash run.sh --set data.splits.train.max_users=80 --set training.max_training_records=512 --set data.splits.test.max_users=10 --set data.splits.test.questions_per_user=20

# 指定测试用户，评测他们的全部问题
bash run.sh --set 'data.splits.test.user_ids=[10,23]' --set data.splits.test.questions_per_user=null

# 切回 LoCoMo，同一入口
bash run.sh --config configs/locomo.json --check
bash run.sh --config configs/locomo.json
```

也可保存单独的实验配置，例如 `configs/my-experiment.json`：

```json
{
  "extends": "personamem_v2.json",
  "training": {
    "steps": 300,
    "learning_rate": 0.00005
  }
}
```

随后运行 `bash run.sh --config configs/my-experiment.json`。两种数据集都写入同一个 `outputs/`。

| 默认 PersonaMem-v2 参数 | 值 / 含义 |
| --- | --- |
| `data.splits.train.max_users` | 24 个候选训练用户 |
| `data.splits.validation.max_users` | 8 个候选验证用户 |
| `data.splits.test.max_users` | 2 个测试用户 |
| `data.splits.*.questions_per_user` | 训练/验证各最多 32 题，测试每用户 4 题；`null` 为全部 |
| `training.max_training_records` / `validation_records` | 最多 128 / 8 条实际记录，过滤后数量以训练清单为准 |
| `training.steps` / `learning_rate` | 100 次参数更新 / 0.0001；batch size 1，并非 100 个 epoch |
| `training.validate_every` | 每 50 步验证，按验证 CE 选择权重 |
| `training.history_strategy` | `evidence`，仅训练/验证使用标注的相关对话片段 |
| `training.history_max_tokens` | 256；超过预算的记录排除并记录，不截断证据 |
| `training.query_max_tokens` | 1536；超过预算的训练问题排除并记录 |
| `evaluation.max_new_tokens` | 128；回答未正常结束、达到长度上限时会报错 |
| `evaluation.alignment_user_limit` | 1；对首个测试用户的完整历史比较训练侧和原生服务的记忆状态；`null` 检查全部用户 |
| `deployment.enabled` | `false`，实验完成后保留现有部署；设为 `true` 则切换服务权重 |

可用 `data.preference_types` 筛选原 CSV 的 `pref_type`（默认 `null`）；`data.history_variant` 支持 `32k` / `128k`，切换后通过 `--prepare-data` 补下载对应文件；`data.download_scope=selected` 只补下载选中用户的历史。换数据版本时同时设置新的 `data.directory`，避免混用文件。

训练默认用短证据窗口以控制单卡反向传播开销。`training.history_strategy=full_history` 可使用完整训练历史，但仍受 `history_max_tokens` 预算约束，32k 数据在小预算下会全部被过滤；它不是默认单卡配置。**测试始终按原顺序写入选中用户的完整历史**，使用 2048 token 分块，不受训练窗口参数影响。每个用户独立建立快照，每道题从该用户的同一快照恢复，测试问题之间不累积内容。历史只读取对话，不写入 expanded persona、参考答案或证据标注。

## 评分从哪里来

PersonaMem-v2 直接复用 `../OmniMemEval/scripts/personamem_v2/` 的公开实现：`pm_search.py` 构建四个选项并解析问题，`pm_responses.py` 提取选项答案，`pm_metric.py` 计算准确率并生成 JSON/XLSX。选项种子使用**原始 CSV 行号**，筛选后不重新编号。运行前逐字核验这些公开文件未被修改。

回答提示词沿用 `PM_ANSWER_PROMPT`；文本检索摘要位置留空，由 MemT 原生记忆读取提供历史信息。这是 MemT 接入适配，未声称复刻其他记忆系统的检索流程。训练前后使用相同问题、选项和标签，任何不一致都会拒绝评分。PersonaMem-v2 不使用 LLM judge，无需外部 API，也不会调用 Ollama。

LoCoMo 则沿用公开的 judge 提示词和汇总函数，用本机 Ollama `qwen3.5:9b`（`http://127.0.0.1:11434`）评分，另做 4 道基本判别检查。它和训练骨干 Qwen3.5-0.8B 是不同模型。

## 日志、回答和结果

所有实验统一写入 `outputs/`；最新实验报告为 `outputs/report.json`，其中 `run_directory` 指向本次实验目录。两种数据集使用相同目录结构，历史实验各保存在自己的实验目录中。

```bash
../.venv/bin/python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path('outputs/report.json').read_text())
for key in ('status', 'run_directory', 'accuracy_before', 'accuracy_after', 'public_score_improved'):
    print(key, r.get(key))
PY
```

| 实验目录内的文件 | 内容 |
| --- | --- |
| `config.json`、`provenance.json`、`data-manifest.json` | 展开配置、源码哈希、所选数据及用户划分 |
| `training/train.jsonl`、`training/validation.jsonl` | 实际训练/验证记录，可检查样本 |
| `training/data-manifest.json` | 过滤原因、实际记录数量和使用的用户 ID |
| `training/training.jsonl` | 每步 loss、梯度范数及验证 CE |
| `training/initial-metrics.json`、`training/training-report.json` | 训练前后 CE、选中步数、显存、冻结骨干校验 |
| `trained-checkpoint/` | 原生可加载权重；骨干和 tokenizer 链接到原模型 |
| `before/responses.json`、`after/responses.json` | 逐题回答、参考选项、用户及原始行号；看回答质量用这两个文件 |
| `before/inference.json`、`after/inference.json` | 每用户历史 token 数、快照和写入耗时 |
| `before/native-alignment.json`、`after/native-alignment.json` | 训练侧和服务端记忆数值一致性，非回答质量指标 |
| `comparison.json` | 公开评分得到的训练前后准确率及百分点差 |
| `official-scoring/personamem_v2/{before,after}/` | 原始逐题对错、公开汇总 JSON、XLSX |
| `logs/` | 数据准备、训练、原生服务、推理和评分日志 |

验证 CE 优于初始化、固定训练样本 CE 下降、骨干冻结校验通过后才导出权重；推理还须通过原生记忆数值一致性检查。`status=complete` 表示流程和评分完成，**不表示测试准确率必然提升**；以 `comparison.json` 和逐题回答为准。默认 8 道测试题用于跑通检查，不足以支撑论文效果结论。

2026-11-28 已完成默认 PersonaMem-v2 全流程，目录为 `outputs/f6775f2c2b0c8dc2/`。实际使用 128 条训练记录、8 条验证记录，训练 100 步，按验证 CE 选择第 50 步权重：

| 检查 / 指标 | 训练前 | 训练后 |
| --- | --- | --- |
| 固定训练样本 CE | 0.6279 | 0.1718 |
| 验证 CE | 0.5642 | 0.1987 |
| 公开四选一准确率，2 用户共 8 题 | 2/8（25%） | 4/8（50%） |

训练峰值显存约 13.35 GiB，骨干冻结校验通过。两个测试用户各写入约 31,900 tokens 的完整历史；训练前后均对首个用户的完整历史检查六层记忆状态，最大相对 L2 误差分别约 1.42% / 1.26%，低于 5% 阈值。检查的用户数及范围均写入结果，不将数值一致性当作回答质量分数。

目录整合后又从新入口完整重跑了一次，结果为 `outputs/47cb75ab7f402a15/`：训练与验证样本和上述实验逐条一致，初始 CE 也相同；验证 CE 降至 0.1956，固定训练 CE 降至 0.1690，但 8 题测试准确率为 **25% → 12.5%**。训练前后原生记忆一致性检查均通过。当前没有保证 GPU 训练逐位确定性；这些单次小样本结果不能说明测试效果稳定提升。最新报告如实指向这次重跑，前一次结果独立保留。

## 代码如何解耦

实现代码集中在 `src/memt_stack/training/`，按职责分层；`training/` 根目录的同名脚本只是 CLI 入口，负责把参数转发给包内实现。

```text
memt/training/                         CLI 入口，仅转发到 memt_stack.training
src/memt_stack/training/
├── config.py                          配置继承、路径展开与参数覆盖
├── artifacts.py                       文件、权重与 checkpoint 校验
├── benchmarks/                        PersonaMem / LoCoMo 数据适配
├── data/prepare.py                    数据下载与清单生成
├── models/                            冻结骨干与记忆模块的训练连接
├── train/                             训练循环与 checkpoint 导出
├── evaluation/                        原生推理、对齐校验、评分与 judge
├── serving/                           部署已验证 checkpoint
├── pipeline/flow.py                   端到端编排、缓存与失败报告
└── vendor/memt_nano_hf/               固定版本的作者记忆实现
tests/training/                        训练/评测测试
```

| 模块 | 职责 |
| --- | --- |
| `src/memt_stack/training/config.py` | 配置继承、路径展开和参数覆盖 |
| `src/memt_stack/training/artifacts.py` | 与编排独立的文件及权重校验工具 |
| `src/memt_stack/training/benchmarks/base.py` | 公共 `UserHistory` / `Question` 数据接口 |
| `src/memt_stack/training/benchmarks/personamem.py`、`locomo.py` | 数据下载、用户划分及样本构造 |
| `src/memt_stack/training/models/memory.py` | Qwen2 冻结骨干与可微记忆参考实现 |
| `src/memt_stack/training/models/qwen35.py` | Qwen3.5 与作者记忆模块的训练侧连接 |
| `src/memt_stack/training/train/native.py` | 通用训练循环、CE 验证、权重选择 |
| `src/memt_stack/training/train/export.py` | 原生 checkpoint 导出 |
| `src/memt_stack/training/evaluation/native_inference.py` | 通用原生推理和用户快照隔离 |
| `src/memt_stack/training/evaluation/validate_native.py` | 训练侧与服务端记忆数值一致性校验 |
| `src/memt_stack/training/evaluation/score_personamem.py`、`score_locomo.py` | 公开评分函数的输入/输出衔接 |
| `src/memt_stack/training/evaluation/judge.py` | 本机 Ollama judge 适配 |
| `src/memt_stack/training/serving/serve.py` | 部署已验证 checkpoint |
| `src/memt_stack/training/pipeline/flow.py` | 顺序、日志、缓存和错误报告 |

调参只需改配置。新增数据集可实现同一接口并在工厂注册；修改记忆机制时不需要改数据划分和评分。`memt/training/native_locomo.py` 保留为旧命令的兼容入口；测试位于 `tests/training/`。

```bash
../.venv/bin/python -m unittest discover -s training -p 'test_*.py'
```

## 使用现有部署

现有服务仍在 `http://127.0.0.1:30000`，指针为 `outputs/deployed.json`，保持此前已验证的 LoCoMo 权重。新 PersonaMem 实验默认不替换它。需要切换时运行 `bash run.sh --set deployment.enabled=true`；此选项形成独立实验配置，并在通过原生推理检查后更新服务。

```bash
systemctl --user status memt-server.service --no-pager
curl -s http://127.0.0.1:30000/memt/capabilities
journalctl --user -u memt-server.service -n 50 --no-pager

PYTHONPATH="$PWD/inference" ../.venv/bin/python -m memt_stack.inference.client --url http://127.0.0.1:30000 --tokenizer ../models/MemT-Qwen3.5-0.8B-Initial --model memt-qwen35-adapted --enable-memory --max-new-tokens 128
```

客户端支持 `/status`、`/read on`、`/read off`、`/save`、`/load ID`、`/reset`、`/quit`。初始目录只提供相同的 tokenizer 和输入格式，实际权重以部署指针为准。

目录迁移的原始元数据保存在 `outputs/layout-original-metadata.zip`，路径对应关系见 `outputs/layout-migration.json`；旧结果保留原实验来源，不冒充当前代码的重新运行结果。

此前 LoCoMo 结果保留在 `outputs/4d690ae7213538af/`：固定训练 CE 3.7746 → 2.2654，验证 CE 2.1913 → 1.5711，公开 judge 的 8 题准确率 1/8 → 2/8。它不等于新 PersonaMem 实验的结果。

## Git 暂停与恢复

2026-11-28 清除了父目录 `/home/ustc1958/lxy/.git/objects/pack/` 中经 Git 确认为垃圾的 85 份 `tmp_pack_*` 临时包，释放约 263.46 GiB。

父目录 Git 已暂停，原 Git 元数据保存在 `/home/ustc1958/.local/share/git-paused/lxy-20261128-125417.git`。原工作文件保持原位，备份中也关闭了自动 GC 和自动维护。删除清单及恢复命令记录在 `/home/ustc1958/.local/share/git-paused/lxy-pause.json`。

需要恢复父目录 Git 时执行：

```bash
mv /home/ustc1958/.local/share/git-paused/lxy-20261128-125417.git /home/ustc1958/lxy/.git
```

`MemT-1.0/` 和 `OmniMemEval/` 自带的 Git 元数据仍用于流程的源码版本核验。运行本流程不会执行提交或上传。
