# 训练与评测实现包入口。入口脚本位于 training/ 根目录，只负责转发到本包。
#
# 目录地图（依赖自下而上）：
#   config.py / artifacts.py   配置展开、文件与权重校验
#   benchmarks/                数据下载、用户划分、统一样本接口
#   models/                    冻结骨干 + 记忆模块的训练侧连接
#   train/                     训练循环与 checkpoint 导出
#   evaluation/                原生推理、数值一致性、公开评分、judge
#   serving/                   部署已验证 checkpoint
#   pipeline/                  顺序编排、缓存、日志与失败报告

"""MemT single-GPU training and evaluation pipeline."""
