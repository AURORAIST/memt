# MemT / GMMR 与 SGLang 的边界

讨论用文档。结论先行，后面是依据和可选方案。文中路径均指本机实际环境。

## 结论

1. **GMMR 不应该进 sglang 仓库。** 它不依赖 sglang 的任何内部 API，把它放进去会让推理框架反向依赖存储后端。
2. **现有三个接入点里，两个是官方机制，只有一个是钩子。** 需要处理的只有 `install_model_loader()`。
3. **这个钩子可以用 sglang 自带参数消掉**，不需要 fork，也不需要重装重编译（见方案 A）。
4. **如果希望 sglang 长期官方支持这一形态**，应该向上游提一个几行的扩展点，而不是把 MemT 代码搬进 sglang（见方案 B）。

## 1. 依赖方向

| 组件 | 依赖什么 | 归属 |
|---|---|---|
| MemT 模型（memory block） | sglang 的 forward、显存分配、attention kernel、scheduler | 通过官方外部模型包接入 |
| GMMR 存储 | `pool.storage`（torch tensor dict）+ 文件系统 | MemT 侧，**不进 sglang** |
| 快照导出/导入 | state pool 的 tensor + 调用时机 | MemT 侧 |

判断标准是依赖方向。GMMR 跑在 sglang 进程里（因为 state pool 在那个进程里），但不使用框架的推理能力：没有 forward、没有 kernel、没有 scheduler。**同进程不等于依赖框架。**

反过来，如果 GMMR 进 sglang，那么"换一个存储后端"就要改 sglang。这比现在的钩子更糟。

## 2. 三个接入点

| 机制 | 位置 | 性质 | 版本风险 |
|---|---|---|---|
| `SGLANG_EXTERNAL_MODEL_PACKAGE` + 模块内 `EntryClass` | `launch.py:493`；sglang `models/registry.py:98-127,133` | 官方扩展点 | 低 |
| `AutoConfig.register("memt_qwen2", ...)` | `models/qwen2/hf_config.py:29-30` | HF 官方扩展点 | 低 |
| `install_model_loader()` 替换 `utils.get_model_architecture` | `models/common/loader.py:14-41` | **钩子** | 高（绑定 0.5.16） |

只有第三个是真问题。

## 3. 这个钩子为什么存在

sglang 选模型类的唯一依据是 `hf_config.architectures`：

```python
# sglang/srt/model_loader/utils.py:198-223
architectures = getattr(model_config.hf_config, "architectures", [])
supported_archs = ModelRegistry.get_supported_archs()
is_native_supported = any(arch in supported_archs for arch in architectures)
...
model_cls, resolved_arch = ModelRegistry.resolve_model_cls(architectures)
```

而外部包注册时，键就是类名（`registry.py:111-125`）。

MemT 的 config 类为了保住 sglang 的原生行为，把 `architectures` 改写成了 `["Qwen2ForCausalLM"]`。于是：

- sglang 查到原生类 → 没有 memory block
- 注册表里那个 `MemTQwen2ForCausalLM` 成了永远查不到的死键
- 实测后果：`runtime/hooks.py:140` 报 `MemT model did not provide memt_state_shapes`

钩子做的事就是：调用原函数前，在浅拷贝上把 `architectures` 换回 MemT 类名（`loader.py:30-36`）。

## 4. 方案 A：用 `--json-model-override-args` 消除钩子

sglang 自带一个受支持的 config 覆盖入口：

```python
# sglang/srt/utils/hf_transformers/config.py:256-257
if model_override_args:
    config.update(model_override_args)
```

该参数在 `ModelConfig` 构造时传入（`configs/model_config.py:274-290`），在 config 类加载完成之后生效。因此传 `{"architectures": ["MemTQwen2ForCausalLM"]}` 就能让 sglang 直接查到 MemT 类，钩子可整体删除。

### 改法

`launch.py` 已经声明了 `--json-model-override-args`（默认 `"{}"`），把它原样透传给 sglang。改动只需：在透传前把 MemT 类名合并进去，然后删除 `loader.py` 的 `install_model_loader()` 及其调用。

### 需要验证的两点

1. **顺序**：`MemTQwen2Config.native_fields()` 的改写与 `config.update(override)` 谁在后面。按代码阅读是 override 在后面（config 类先构造，再 update），但必须实测确认。
2. **副作用**：`_model_impl_from_architecture` 等按类名推断的路径遇到 `MemTQwen2ForCausalLM` 会落到哪个分支，是否会改变 attention backend 或 model_impl 的选择。

### 验证步骤

1. `--dry-run` 确认配置能通过；
2. 起服务，看日志里 `Load weight end ... type=` 是否为 `MemTQwen2ForCausalLM`；
3. 发一次 chat 确认能出 token；
4. 跑现有单测（`inference/tests`）确认映射断言未受影响。

### 风险与收益

- 风险：类名进入更多 sglang 内部判断，可能在边缘路径（多模态判定、speculative）产生差异；这些路径本项目未使用。
- 收益：删除 10 行版本耦合代码，去掉对 sglang 内部函数签名的依赖。

## 5. 方案 B：向上游提扩展点

如果目标是"SGLang 长期官方支持 MemT 这类形态"，该提的是扩展点，不是实现。当前缺口很具体：**注册表只能按 `architectures` 里的类名查找，不能按 `model_type` 指定实现类。**

可提的形态（几行量级）：

- 允许 `ModelRegistry` 显式登记 `model_type -> class` 映射，`get_model_architecture` 优先命中；
- 或者把"覆盖 `architectures`"变成官方认可语义（`--json-model-override-args` 已经能用，但语义是隐式的）。

价值对上游成立：任何"同一 backbone、替换模型类"的适配（不仅仅是 MemT）都会遇到同一个问题。

成本：PR 评审、版本跟进、跨版本兼容。属于另一个量级的投入。

## 6. 方案 C：维持现状

保持钩子，但满足两个条件：

- `loader.py` 注释写清绑定 `pinned SGLang 0.5.16`，以及升级时的检查点；
- 有测试锁住 `model_type -> 类名` 映射（已有 `tests/test_qwen2_support.py`）。

代价是每次升 sglang 都要人工确认 `get_model_architecture` 是否还长这样。

## 7. 影响成本的环境事实

- `site-packages/sglang` 是**安装副本**（2025-11-27），不是 editable 安装。改 `infra/sglang` 源码树**不会**影响运行环境。
- `infra/sglang` 是独立 git 仓库（detached HEAD），与安装副本可能已经漂移。
- 因此"把实现合并进 sglang"在本环境等于**重装/重编译**（sglang 含 `sgl-kernel` 等编译组件），不是改文件就生效。

这一条直接影响排序：方案 A 是零重装路径，方案 B 才需要动 sglang 本体。

## 8. 明确不做的事

**不把 GMMR 放进 sglang。** 理由见第 1 节：依赖方向反了，且会降低存储后端的可替换性。快照持久化属于 MemT 的应用层，不属于推理框架。

## 建议顺序

1. 先做方案 A 的验证（成本最低，收益明确：去掉唯一钩子）；
2. 若 A 通过，钩子删除，方案 C 的维护负担同时消失；
3. 若团队希望长期形态被上游接受，再推进方案 B。

## 实施结果（方案 A 已落地）

探针结论：`--json-model-override-args` 的 `architectures` 覆盖**赢过** `native_fields()` 的改写；注册表解析得到 `MemTQwen2ForCausalLM`；`model_impl` 落在 `ModelImpl.SGLANG` 标准分支。

改动三处：

1. `models/common/loader.py` —— 删除 `install_model_loader()`，只保留 `MEMT_ARCHITECTURES` 映射表；
2. `launch.py` —— 把 `architectures` 合并进引擎的 `--json-model-override-args`，并记录在 `options.model_override`；`bootstrap()` 不再安装钩子；
3. `validation.py` —— 防篡改检查改为与 `prepare()` 决定的 override 比较（原先硬编码 `{"memt_runtime": ...}`，加字段后会误报 `Engine overrides differ`）。

验证：真实启动日志为 `type=MemTQwen2ForCausalLM`，推理正常；GMMR 端到端（导出 → 删共享文件 → 导入 `has_memory: true`）通过；测试 66 项全过，其中新增一条 sglang 解析哨兵，可在升级 sglang 时提前发现语义变化。

