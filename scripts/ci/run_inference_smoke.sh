#!/usr/bin/env bash
# Live GPU regression: start the inference server, run two client examples,
# verify the matrix-memory snapshot backend, then shut the server down.
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/memt/inference:${REPO_ROOT}/components/matrix_memory:${PYTHONPATH:-}"
cd "${REPO_ROOT}"

PY="${MEMT_CI_PYTHON:?runner .env must set MEMT_CI_PYTHON}"
MODEL="${MEMT_MODEL_PATH:-$HOME/lxy/RSI/models/MemT-Qwen3.5-0.8B-Initial}"
PORT="${MEMT_CI_PORT:-31000}"
BASE="http://127.0.0.1:${PORT}"
TMP="${RUNNER_TEMP:-/tmp}"
STATE_DIR="$(mktemp -d "${TMP}/memt-ci-state.XXXXXX")"
SERVER_LOG="$(mktemp "${TMP}/memt-ci-server.XXXXXX.log")"
CLIENT_LOG="$(mktemp "${TMP}/memt-ci-client.XXXXXX.log")"
PID=""

cleanup() {
  if [ -n "${PID}" ] && kill -0 "${PID}" 2>/dev/null; then
    kill "${PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "${PID}" 2>/dev/null || break
      sleep 1
    done
    kill -9 "${PID}" 2>/dev/null || true
    wait "${PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

[ -d "${MODEL}" ] || { echo "missing model directory: ${MODEL}"; exit 1; }
if curl -sf -m 1 "${BASE}/memt/capabilities" >/dev/null 2>&1; then
  echo "port ${PORT} is already serving a MemT instance"
  exit 1
fi

MODE="${MEMT_CI_MODE:-resident}"
EXTRA=()
SESSIONS=2
RUNNING=2
COMMITS=1
PROBE_ARGS=()
REPORT=u35-coordinated-http.json
if [ "${MODE}" = coordinated ] || [ "${MODE}" = joint ]; then
  SESSIONS=3
  RUNNING=1
  EXTRA=(--coordinated-hbm-bytes 67108864 --coordinated-host-bytes 536870912
    --coordinated-ssd-bytes 4294967296
    --json-model-override-args '{"memt_runtime":{"tenant_budget_bytes":4294967296,"tenants":[["a",16777216,2147483648,null],["b",16777216,2147483648,null]],"tenant_sessions":[["a1","a"],["a2","a"],["b1","b"]],"tenant_default_id":"a"}}')
  if [ "${MODE}" = joint ]; then
    RUNNING=2
    COMMITS=2
    EXTRA+=(--coordinated-max-running-requests 2 --coordinated-resident-query
      --coordinated-head-vabp --coordinated-pipeline-depth 2
      --coordinated-pinned-bytes 16777216)
    export MEMT_JOINT_BATCH_WINDOW_MS="${MEMT_JOINT_BATCH_WINDOW_MS:-10}"
    PROBE_ARGS+=(--joint)
    REPORT=u36-coordinated-http.json
  fi
elif [ "${MODE}" != resident ]; then
  echo "unsupported CI mode: ${MODE}"
  exit 1
fi

env -u LD_LIBRARY_PATH \
  MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH=0 MEMT_EXPERIMENT_NATIVE_RADIX_CACHE=0 \
  MEMT_EXPERIMENT_QUERY_CHUNKS=0 \
  MEMT_STATE_BACKEND=memt_stack.matrix_memory \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  "${PY}" -m memt_stack.inference.launch \
  --model-path "${MODEL}" \
  --host 127.0.0.1 --port "${PORT}" --state-directory "${STATE_DIR}" \
  --tp-size 1 --ep 1 --dp-size 1 --max-sessions-per-rank "${SESSIONS}" \
  --max-inflight-commits-per-rank "${COMMITS}" --min-kv-tokens 256 \
  --context-length 8192 --max-prefill-tokens 4096 --max-total-tokens 8192 \
  --max-running-requests "${RUNNING}" --mem-fraction-static 0.3 --dtype bfloat16 \
  --attention-backend triton --linear-attn-backend triton \
  --moe-runner-backend triton --sampling-backend pytorch \
  --mamba-ssm-dtype float32 --disable-custom-all-reduce \
  "${EXTRA[@]}" >"${SERVER_LOG}" 2>&1 &
PID=$!

ready=0
for _ in $(seq 1 150); do
  if curl -sf -m 2 "${BASE}/memt/capabilities" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if ! kill -0 "${PID}" 2>/dev/null; then
    echo "server exited during startup"
    tail -40 "${SERVER_LOG}"
    exit 1
  fi
  sleep 2
done
if [ "${ready}" != "1" ]; then
  echo "server did not become ready"
  tail -80 "${SERVER_LOG}"
  exit 1
fi

if [ "${MODE}" = coordinated ] || [ "${MODE}" = joint ]; then
  env -u LD_LIBRARY_PATH "${PY}" tests/inference/integration/coordinated_http.py \
    --checkpoint "${MODEL}" --url "${BASE}" --output "${TMP}/${REPORT}" "${PROBE_ARGS[@]}" \
    >"${CLIENT_LOG}" 2>&1 || { tail -80 "${CLIENT_LOG}"; tail -80 "${SERVER_LOG}"; exit 1; }
  cat "${CLIENT_LOG}"
  echo "Coordinated HTTP smoke (${MODE}) PASSED"
  exit 0
fi

env -u LD_LIBRARY_PATH "${PY}" memt/inference/examples/generate.py "${MODEL}" --url "${BASE}" >"${CLIENT_LOG}" 2>&1 \
  || { echo "generate.py failed"; tail -40 "${CLIENT_LOG}"; exit 1; }

env -u LD_LIBRARY_PATH "${PY}" memt/inference/examples/commit_history.py "${MODEL}" --url "${BASE}" >>"${CLIENT_LOG}" 2>&1 \
  || { echo "commit_history.py failed"; tail -40 "${CLIENT_LOG}"; exit 1; }

grep -q "Restored messages" "${CLIENT_LOG}" || { echo "snapshot restore missing"; tail -40 "${CLIENT_LOG}"; exit 1; }
test -f "${STATE_DIR}/memt_stack.matrix_memory/rank-0/index.json" \
  || { echo "matrix-memory snapshot index missing"; find "${STATE_DIR}" -maxdepth 3 -type f; exit 1; }

echo "GPU inference smoke PASSED"
