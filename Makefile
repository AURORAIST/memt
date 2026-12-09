PYTHON ?= python3
VENV ?= .venv
PY := $(abspath $(VENV))/bin/python
PIP := $(PY) -m pip
# The live contract check needs the installed package plus the patched SGLang
# runtime; the workspace venv lives one level above this stack.
VERIFY_VENV ?= $(if $(wildcard ../.venv-memt/bin/python),../.venv-memt,$(VENV))
VERIFY_PY := $(abspath $(VERIFY_VENV))/bin/python
VERIFY_PYTHONPATH := $(abspath src):$(abspath ../.sglang-native-e28-hicache-graphs/patched/python):$(abspath memt/inference)
VERIFY_MODEL ?= $(abspath ../models)/MemT-Qwen2-0.5B-Initial
VERIFY_CONTEXT ?= 2048

.PHONY: help venv install install-server install-client apply-patches \
	test test-architecture test-matrix-memory test-snapshot-store test-inference test-training lint verify clean

help:
	@echo "make install        创建 .venv 并安装 memt-stack（含 dev/client 依赖）"
	@echo "make install-client 同上，仅客户端依赖"
	@echo "make install-server 安装服务端依赖 (sglang/torch, 需 GPU)"
	@echo "make apply-patches  对 third_party/sglang 应用 MemT 补丁"
	@echo "make test           运行四个子包的单元测试"
	@echo "make lint           ruff 检查"
	@echo "make verify         启动临时服务并执行端到端契约检查"
	@echo "                    （VERIFY_MODEL=... VERIFY_CONTEXT=... 可覆盖）"

venv:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -U pip setuptools wheel

install: venv
	$(PIP) install -e ".[dev,client]"

install-client: install

install-server: venv
	$(PIP) install -e ".[dev,server]"

apply-patches:
	$(PY) memt/inference/tools/apply_sglang_patch.py third_party/sglang decode-owners --apply

test: test-architecture test-matrix-memory test-snapshot-store test-inference test-training

test-architecture:
	$(PY) -m pytest tests/test_architecture.py -q

test-matrix-memory:
	$(PY) -m pytest tests/matrix_memory -q

test-snapshot-store:
	$(PY) -m pytest tests/snapshot_store -q

test-inference:
	$(PY) -m pytest tests/inference -q

test-training:
	$(PY) -m pytest tests/training -q

lint:
	ruff check src/memt_stack memt/inference/tools memt/training

verify:
	@test -x $(VERIFY_PY) || { echo "missing python: $(VERIFY_PY)"; exit 1; }
	cd memt/inference && PYTHONPATH=$(VERIFY_PYTHONPATH) $(VERIFY_PY) -m tools.experiments.verify \
		--model $(VERIFY_MODEL) --context $(VERIFY_CONTEXT)

clean:
	rm -rf $(VENV)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
