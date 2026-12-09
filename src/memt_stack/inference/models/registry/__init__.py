# SGLang 外部模型注册入口包。
# 每个模块先安装运行时钩子，再用 EntryClass 暴露一个模型类；
# launch.py 把 SGLANG_EXTERNAL_MODEL_PACKAGE 指向本包，供 SGLang 扫描注册。

"""SGLang registry entry modules for the MemT model families."""
