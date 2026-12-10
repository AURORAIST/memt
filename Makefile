PYTHON ?= python3
# Prefer the workspace venv used by the unified runtime; fall back to .venv.
VENV ?= $(if $(wildcard ../.venv-memt/bin/python),../.venv-memt,.venv)
PY := $(abspath $(VENV))/bin/python
PIP := $(PY) -m pip
STACK_PYTHONPATH := $(abspath src)
# The live contract check needs the installed package plus the patched SGLang
# runtime; the workspace venv lives one level above this stack.
VERIFY_VENV ?= $(if $(wildcard ../.venv-memt/bin/python),../.venv-memt,$(VENV))
VERIFY_PY := $(abspath $(VERIFY_VENV))/bin/python
VERIFY_PYTHONPATH := $(abspath src):$(abspath ../.sglang-native-e28-hicache-graphs/patched/python):$(abspath memt/inference)
VERIFY_MODEL ?= $(abspath ../models)/MemT-Qwen2-0.5B-Initial
VERIFY_CONTEXT ?= 2048
DEV_SH := $(abspath scripts/dev-up.sh)
DASHBOARD_PORT ?= 8099
DASHBOARD_UPSTREAM ?= http://127.0.0.1:30362
DASHBOARD_FLAGS ?= --proxy
STATE_PORT ?= 8098
STATE_DB ?= /tmp/memt-state.db

.PHONY: help venv install install-server install-client apply-patches \
	test test-architecture test-matrix-memory test-snapshot-store test-inference test-training test-dashboard lint verify clean \
	dev-up dev-down dev-restart dev-status dev-logs dashboard state-service

help:
	@echo "make install        创建 .venv 并安装 memt-stack（含 dev/client 依赖）"
	@echo "make install-client 同上，仅客户端依赖"
	@echo "make install-server 安装服务端依赖 (sglang/torch, 需 GPU)"
	@echo "make apply-patches  对 third_party/sglang 应用 MemT 补丁"
	@echo "make test           运行四个子包的单元测试"
	@echo "make lint           ruff 检查"
	@echo "make verify         启动临时服务并执行端到端契约检查"
	@echo "                    （VERIFY_MODEL=... VERIFY_CONTEXT=... 可覆盖）"
	@echo "make dashboard      启动观测看板（默认 :8099，代理 30362）"
	@echo "make state-service  启动多用户状态控制面（默认 :8098）"
	@echo "make dev-up         启动本地开发服务（默认 30362 / Qwen3.5-0.8B）"
	@echo "make dev-down       停止 dev-up 启动的服务"
	@echo "make dev-restart    重启 dev-up 启动的服务"
	@echo "make dev-status     查看进程/健康/能力"
	@echo "make dev-logs       查看最近日志"
	@echo "                    （DEV_PORT / DEV_MODEL / DEV_STATE_DIR / DEV_GPUS 等可覆盖）"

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

test: test-architecture test-root test-matrix-memory test-snapshot-store test-inference test-training test-dashboard

test-architecture:
	$(PY) -m pytest tests/test_architecture.py -q

test-root:
	$(PY) -m pytest tests/test_*.py --ignore=tests/test_architecture.py -q

test-matrix-memory:
	$(PY) -m pytest tests/matrix_memory -q

test-snapshot-store:
	$(PY) -m pytest tests/snapshot_store -q

test-inference:
	$(PY) -m pytest tests/inference -q

test-training:
	$(PY) -m pytest tests/training -q

test-dashboard:
	PYTHONPATH=$(STACK_PYTHONPATH) $(PY) -m pytest tests/dashboard -q

lint:
	ruff check src/memt_stack memt/inference/tools memt/training

verify:
	@test -x $(VERIFY_PY) || { echo "missing python: $(VERIFY_PY)"; exit 1; }
	cd memt/inference && PYTHONPATH=$(VERIFY_PYTHONPATH) $(VERIFY_PY) -m tools.experiments.verify \
		--model $(VERIFY_MODEL) --context $(VERIFY_CONTEXT)

dev-up:
	@bash $(DEV_SH) start

dev-down:
	@bash $(DEV_SH) stop

dev-restart:
	@bash $(DEV_SH) restart

dev-status:
	@bash $(DEV_SH) status

dev-logs:
	@bash $(DEV_SH) logs

dashboard:
	PYTHONPATH=$(STACK_PYTHONPATH) $(PY) -m memt_stack.dashboard \
		--upstream $(DASHBOARD_UPSTREAM) --listen 0.0.0.0 --port $(DASHBOARD_PORT) $(DASHBOARD_FLAGS)

state-service:
	PYTHONPATH=$(STACK_PYTHONPATH) $(PY) -m memt_stack.state_service \
		--db $(STATE_DB) --host 127.0.0.1 --port $(STATE_PORT)

clean:
	rm -rf $(VENV)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
