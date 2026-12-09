"""Experiment control: paired trials, immutable configuration and telemetry."""
import csv
import subprocess

MODES = ("fifo-serial", "vabp-serial", "fifo-pipe2", "vabp-pipe2")


def mode_order(index):
    # Balanced Latin square: position and first-order carryover balanced
    # across each block of four trials.
    orders = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
    return tuple(MODES[i] for i in orders[index % 4])


def require_clean_checkout(root):
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=root, text=True)
    if status.strip():
        raise RuntimeError("tracked checkout is dirty; commit changes before measurement")


def telemetry(device):
    if not device.startswith("cuda"):
        return {"available": False, "reason": "CPU backend"}
    fields = ("uuid", "driver_version", "temperature.gpu", "clocks.current.sm",
              "clocks.current.memory", "memory.used", "utilization.gpu")
    try:
        index = device.split(":", 1)[1] if ":" in device else "0"
        # Physical NVML index may not equal the logical CUDA ordinal when masked.
        import os
        if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
            return {"available": False, "reason": "CUDA device mapping is masked"}
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", index, "--query-gpu=" + ",".join(fields),
             "--format=csv,noheader,nounits"], text=True, timeout=10)
        values = next(csv.reader(raw.splitlines(), skipinitialspace=True))
        if len(values) != len(fields):
            raise ValueError("unexpected telemetry columns")
        return {"available": True, **dict(zip(fields, values))}
    except (OSError, subprocess.SubprocessError, ValueError, StopIteration) as error:
        return {"available": False, "reason": str(error)}
