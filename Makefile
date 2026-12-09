PYTHON ?= python3
VENV ?= .venv
PY := $(abspath $(VENV))/bin/python
PIP := $(PY) -m pip

.PHONY: help venv install install-server install-client apply-patches \
	test test-architecture test-matrix-memory test-snapshot-store test-inference test-training lint verify clean

help:
	@echo "make install        创建 .venv 并安装 memt-stack（含 dev/client 依赖）"
	@echo "make install-client 同上，仅客户端依赖"
	@echo "make install-server 安装服务端依赖 (sglang/torch, 需 GPU)"
	@echo "make apply-patches  对 third_party/sglang 应用 MemT 补丁"
	@echo "make test           运行四个子包的单元测试"
	@echo "make lint           ruff 检查"
	@echo "make verify         打印端到端契约检查用法"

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
	@echo "启动 MemT 服务后执行："
	@echo "  cd memt/inference && PYTHONPATH=. $(PY) -m tools.experiments.verify --context 2048"

clean:
	rm -rf $(VENV)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
