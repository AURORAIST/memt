#!/usr/bin/env bash
# Run the production NativeGroupExecutor CUDA replay tests and capture one
# representative two-transaction replay with Nsight Systems.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT="${U47_OUT_DIR:-$ROOT/artifacts/u47-cuda-replay}"
mkdir -p "$OUT"
PYTHON="${PYTHON:-python}"

echo "== U4.7 CUDA replay preflight =="
"$PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; refusing to label CPU replay as GPU evidence")
print("torch:", torch.__version__)
print("cuda runtime:", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
PY
command -v pytest >/dev/null || { echo "pytest is required" >&2; exit 2; }
command -v nsys >/dev/null || { echo "Nsight Systems (nsys) is required" >&2; exit 2; }

echo "== Full CUDA NativeGroupExecutor matrix =="
pytest -q tests/inference/runtime/test_native_group_executor.py::test_group_stages_two_real_transactions \
  -k cuda --junitxml="$OUT/native-group-cuda.xml" \
  2>&1 | tee "$OUT/native-group-cuda.log"

echo "== Nsight Systems capture: successful two-lane FIFO replay =="
nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=node --sample=none \
  -o "$OUT/u47-two-lane" \
  pytest -q 'tests/inference/runtime/test_native_group_executor.py::test_group_stages_two_real_transactions[cuda:0-False-False-fifo]'

echo "== Export timeline for inspection =="
nsys export --type sqlite --force-overwrite=true \
  -o "$OUT/u47-two-lane.sqlite" "$OUT/u47-two-lane.nsys-rep"

echo "Artifacts:"
printf '  %s\n' "$OUT/native-group-cuda.xml" "$OUT/native-group-cuda.log" \
  "$OUT/u47-two-lane.nsys-rep" "$OUT/u47-two-lane.sqlite"
echo "Inspect CUDA API, memcpy, kernel, stream, and graph-node intervals in the exported trace."
