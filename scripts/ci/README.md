# GPU runner

The `inference-gpu` job runs on a self-hosted runner with labels:

```
self-hosted, Linux, X64, gpu, memt
```

Runner directory: `~/actions-runner-memt`. It reads `~/actions-runner-memt/.env`:

```bash
MEMT_CI_PYTHON=/home/ustc1958/lxy/RSI/.venv-memt/bin/python
MEMT_MODEL_PATH=/home/ustc1958/lxy/RSI/models/MemT-Qwen3.5-0.8B-Initial
MEMT_CI_PORT=31000
```

The job does two things:

1. `pytest tests/inference tests/snapshot_store` on the GPU host.
2. `scripts/ci/run_inference_smoke.sh`: launch a real server, run
   `examples/generate.py` and `examples/commit_history.py`, and verify the
   matrix-memory snapshot index exists.

Service management (user systemd):

```bash
systemctl --user status memt-gpu-runner
systemctl --user restart memt-gpu-runner
journalctl --user -u memt-gpu-runner -f
```

Security: the GPU job only runs for trusted pushes to `main` /
`integration/v3.4-unified` and manual `workflow_dispatch`. Do not enable it
for fork pull requests.


## U3 coordinated acceptance

GPU CI additionally runs actual Qwen memory-block single/joint numerical
comparison, protected windows, serial HTTP and joint HTTP with real
cancellation. All three JSON reports must belong to the same commit and run;
the release gate refuses stale or missing evidence.

Optional runner environment:

```bash
MEMT_DEEPSEEK_MODEL_PATH=/path/to/MemT-1.0-Flash
MEMT_CI_SOAK_ROUNDS=100
```

DeepSeek reads only the selected trained memory parameters, not the entire
backbone. This is memory-layer conformance, not full Flash HTTP serving.
Absent weights are reported as unverified. The standalone joint HTTP test defaults to eight bounded rounds. The GPU CI
release regression explicitly runs 100 rounds with repeated state publication
and requires the extended soak evidence. This is not a proof of long-duration
reliability or starvation freedom.

Reproduce on the GPU host from a clean checkout (with the existing
`MEMT_CI_PYTHON` / `MEMT_MODEL_PATH` environment):

```bash
export GITHUB_SHA="$(git rev-parse HEAD)"
export GITHUB_RUN_ID="local-$(date +%s)"
export RUNNER_TEMP="$(mktemp -d)"
export PYTHONPATH="$PWD:$PWD/src:$PWD/memt/inference:$PWD/components/matrix_memory"
"$MEMT_CI_PYTHON" -m pytest tests/inference tests/snapshot_store -q
"$MEMT_CI_PYTHON" tests/inference/integration/coordinated_checkpoint.py --checkpoint "$MEMT_MODEL_PATH" --output "$RUNNER_TEMP/u3-coordinated-checkpoint.json"
MEMT_CI_MODE=coordinated bash scripts/ci/run_inference_smoke.sh
MEMT_CI_MODE=joint MEMT_CI_SOAK_ROUNDS=100 bash scripts/ci/run_inference_smoke.sh
# Set MEMT_DEEPSEEK_MODEL_PATH to a real Flash checkpoint before this command:
"$MEMT_CI_PYTHON" tests/inference/integration/coordinated_checkpoint.py --checkpoint "$MEMT_DEEPSEEK_MODEL_PATH" --output "$RUNNER_TEMP/u3-deepseek-checkpoint.json"
"$MEMT_CI_PYTHON" scripts/ci/check_u3_evidence.py --directory "$RUNNER_TEMP" --sha "$GITHUB_SHA" --run-id "$GITHUB_RUN_ID" --output "$RUNNER_TEMP/u3-release-evidence.json" --require-full
```

The runner's standard CI now requires the 100-round soak but does not require
optional DeepSeek weights; `--require-full` is the explicit full evidence gate.
The standalone eight-round probe remains available for quick local diagnosis.
