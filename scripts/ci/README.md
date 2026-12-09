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
`refactor/unified-package-api` and manual `workflow_dispatch`. Do not enable it
for fork pull requests.
