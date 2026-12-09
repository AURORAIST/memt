# 数据集适配层入口。各 benchmark 实现同一接口，训练与原生推理共用。

"""Dataset adapters expose the same interface to training and native inference."""


def get_benchmark(config):
    name = config.get("data", {}).get("name", config["evaluation"]["benchmark"])
    if name != config["evaluation"]["benchmark"]:
        raise ValueError("data.name and evaluation.benchmark must match")
    if name == "locomo":
        from memt_stack.training.benchmarks.locomo import LoCoMo

        return LoCoMo(config)
    if name == "personamem_v2":
        from memt_stack.training.benchmarks.personamem import PersonaMem

        return PersonaMem(config)
    raise ValueError(f"Unknown benchmark: {name}; supported: locomo, personamem_v2")
