# 临时诊断目录

临时探针、一次性 GPU 检查及其输出放在本目录，默认忽略；当前没有需要保留的探针。不要将诊断代码导入 `memt_stack.inference/`。

- CPU 正式测试：`tests/` 各职责目录，通用矩阵测试在 `tests/matrix/`。
- 真实 GPU 集成：`tests/integration/`，显式提供 checkpoint 或输出路径。
- 容量和性能：复用 `tools/capacity_report.py`、`single_user_baseline.py` 等正式入口。
- Smoke：若需要独立服务启动检查，使用 `tests/smoke/`；目前不创建占位脚本。
- 结果和日志：写 `/tmp` 或调用方指定的输出目录；不要提交缓存和二进制运行产物。

诊断脚本需要长期维护时，应先归入对应正式测试或工具，并明确输入、输出和依赖。
