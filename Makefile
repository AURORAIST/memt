PYTHON ?= python3
VENV ?= .venv
PY := $(abspath $(VENV))/bin/python
PIP := $(abspath $(VENV))/bin/pip

.PHONY: help venv install install-server install-client apply-patches \
	test test-gmmr test-gmmr-store test-memt lint verify clean

help:
	@echo "make install        创建 .venv 并安装 gmmr / gmmr-store / memt-sglang"
	@echo "make install-client 额外安装 MemT 客户端依赖 (transformers)"
	@echo "make install-server 额外安装 MemT 服务端依赖 (sglang/torch, 需 GPU)"
	@echo "make apply-patches  对 third_party/sglang 应用 MemT 补丁"
	@echo "make test           运行三个组件的单测"
	@echo "make lint           ruff 检查"
	@echo "make verify         打印端到端契约检查用法"

venv:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -U pip setuptools wheel

install: venv
	$(PIP) install -e "packages/gmmr[dev]"
	$(PIP) install -e packages/gmmr/gmmr_store
	$(PIP) install -e memt/inference

install-client: install
	$(PIP) install -e "memt/inference[client]"

install-server: install
	$(PIP) install -e "memt/inference[server]"

apply-patches:
	$(PY) memt/inference/tools/apply_sglang_patch.py third_party/sglang decode-owners --apply

test: test-gmmr test-gmmr-store test-memt

test-gmmr:
	$(PY) -m pytest packages/gmmr/tests -q

test-gmmr-store:
	$(PY) -m pytest packages/gmmr/gmmr_store/tests -q

test-memt:
	cd memt/inference && $(PY) -m pytest tests -q

lint:
	ruff check packages/gmmr/gmmr packages/gmmr/gmmr_store/gmmr_store \
		memt/inference/memt_sglang memt/inference/tools memt/training

verify:
	@echo "启动 MemT 服务后执行："
	@echo "  cd memt/inference && PYTHONPATH=. $(PY) -m tools.experiments.verify --context 2048"

clean:
	rm -rf $(VENV)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
