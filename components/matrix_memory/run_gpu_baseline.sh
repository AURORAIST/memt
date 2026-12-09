#!/usr/bin/env bash
# Reuse the existing MemT/GMMR dependencies and import this checkout directly.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"
python_bin="${GMMR_PYTHON:-$repo_dir/../../.venv/bin/python}"
out_dir="${1:-$repo_dir/local-runs/$(date +%Y%m%d-%H%M%S)-gpu}"
mkdir -p "$out_dir"
out_dir="$(cd -- "$out_dir" && pwd)"
export PYTHONPATH="$repo_dir"
export PYTHONUNBUFFERED=1

run_logged() {
    local name="$1"
    shift
    printf '\nRunning %s\n' "$name"
    if "$@" > "$out_dir/$name.log" 2>&1; then
        tail -n 8 "$out_dir/$name.log"
    else
        local result=$?
        cat "$out_dir/$name.log"
        return "$result"
    fi
}

"$python_bin" - "$out_dir/environment.json" <<'PY'
import json
from pathlib import Path
import platform
import subprocess
import sys

import memt_stack.matrix_memory
import numpy
import torch

root = Path.cwd()
assert Path(memt_stack.matrix_memory.__file__).resolve().is_relative_to(root), memt_stack.matrix_memory.__file__
assert torch.cuda.is_available(), 'A working CUDA-enabled PyTorch is required'
assert torch.arange(16, device='cuda:0').sum().item() == 120
torch.cuda.synchronize()
info = {
    'python': sys.executable, 'python_version': platform.python_version(),
    'numpy': numpy.__version__, 'torch': torch.__version__,
    'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
    'memt_stack.matrix_memory': memt_stack.matrix_memory.__version__, 'gmmr_path': memt_stack.matrix_memory.__file__,
    'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'branch': subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip(),
    'tracked_changes': subprocess.check_output(
        ['git', 'status', '--porcelain', '--untracked-files=no'], text=True),
    'nvidia_smi': subprocess.check_output(['nvidia-smi'], text=True),
}
Path(sys.argv[1]).write_text(json.dumps(info, indent=2) + '\n')
print(json.dumps(info, indent=2))
PY

run_logged smoke_cuda "$python_bin" -m memt_stack.matrix_memory --device cuda:0
run_logged pytest "$python_bin" -m pytest -q -rs tests --junitxml="$out_dir/pytest.xml"
run_logged cuda_acceptance "$python_bin" -m pytest -v -rs \
    tests/planning/test_live_pipeline_cuda.py \
    tests/execution/test_page_output_pipeline_cuda.py \
    tests/device/test_device_candidate.py

# The original 256x256 setting exceeds the default metadata-entry budget at
# 4 GiB on this branch. The existing page-size option avoids that limit.
run_logged standalone_4gib "$python_bin" -m benchmarks.standalone_e2e \
    --size-mib 4096 --pool-mib 1024 --page-side 512 --device cuda:0 \
    --out "$out_dir/standalone_4gib.json"

# Four modes, with both reuse and no-reuse inputs. Smoke results validate
# execution and values; they are not controlled performance measurements.
for pattern in cyclic unique; do
    run_logged "vabp_$pattern" "$python_bin" -m benchmarks.vabp.runner \
        --device cuda:0 --pattern "$pattern" --page-bytes 1048576 \
        --tiles 64 --ready-window 8 --smoke --warmups 1 --repeats 1 \
        --out "$out_dir/vabp"
done

printf '\nGPU baseline passed. Results: %s\n' "$out_dir"
