"""Render publication figures from model-tagged latest experiment results."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .common import INFERENCE_DIR, RESULTS_DIR  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 200,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
COLORS = ["#2f6db3", "#d97706", "#3f8f5b", "#9b4dca", "#b23b3b"]


def load(name):
    """Return {model_tag: payload} for every tagged latest result."""
    prefix = f"latest-{name}-"
    payloads = {}
    for path in sorted(RESULTS_DIR.glob(prefix + "*.json")):
        payloads[path.stem[len(prefix) :]] = json.loads(path.read_text())
    return payloads


def save(figure, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        figure.savefig(out / f"{name}.{suffix}", bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {out / (name + '.png')}")


def plot_e1(payloads, out):
    for tag, payload in payloads.items():
        arms = payload.get("arms") or []
        if not arms:
            continue
        loads = sorted({arm["load"] for arm in arms})
        names = []
        for arm in arms:
            if arm["arm"] not in names:
                names.append(arm["arm"])
        width = 0.8 / max(1, len(names))
        figure, axis = plt.subplots(figsize=(5.2, 3.2))
        for index, name in enumerate(names):
            values = [
                next(
                    (
                        arm["goodput"]
                        for arm in arms
                        if arm["arm"] == name and arm["load"] == load
                    ),
                    0.0,
                )
                for load in loads
            ]
            axis.bar(
                [position + index * width for position in range(len(loads))],
                values,
                width,
                label=name,
                color=COLORS[index % len(COLORS)],
            )
        axis.set_xticks(range(len(loads)), [str(load) for load in loads])
        axis.set_xlabel("offered sessions")
        axis.set_ylabel("goodput (turns/s)")
        axis.set_title(f"E1 capacity elasticity ({tag})")
        axis.legend(frameon=False)
        save(figure, out, f"e1-capacity-{tag}")


def plot_e2(payloads, out):
    for tag, payload in payloads.items():
        rows = payload.get("rows") or {}
        if not rows:
            continue
        series = defaultdict(lambda: defaultdict(list))
        for entries in rows.values():
            for entry in entries.values():
                series[(entry["arm"], entry.get("mode", ""))][entry["length"]].append(
                    entry["second_turn_ms"]
                )
        figure, axis = plt.subplots(figsize=(5.2, 3.2))
        labels = {
            ("kv", "disk"): "memory+KV (disk)",
            ("kv", "staged"): "memory+KV (staged)",
            ("memory", "disk"): "memory only",
            ("recompute", "disk"): "re-prefill",
        }
        for index, ((arm, mode), points) in enumerate(sorted(series.items())):
            if (arm, mode) not in labels:
                continue
            lengths = sorted(points)
            axis.plot(
                lengths,
                [sum(points[length]) / len(points[length]) for length in lengths],
                marker="o",
                color=COLORS[index % len(COLORS)],
                label=labels[(arm, mode)],
            )
        axis.set_xscale("log", base=2)
        axis.set_xlabel("history tokens")
        axis.set_ylabel("second turn (ms)")
        axis.set_title(f"E2 restore vs re-prefill ({tag})")
        axis.legend(frameon=False)
        save(figure, out, f"e2-crossover-{tag}")


def plot_e3(payloads, out):
    for tag, payload in payloads.items():
        arms = payload.get("arms") or []
        if not arms:
            continue
        names = [arm["config"]["name"] for arm in arms]
        figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
        for axis, key, title in (
            (axes[0], "create_p99_ms", "create p99 (ms)"),
            (axes[1], "latency_p95_ms", "query p95 (ms)"),
        ):
            axis.bar(
                range(len(names)),
                [arm.get(key, 0.0) for arm in arms],
                color=COLORS[0],
            )
            axis.set_xticks(range(len(names)), names, rotation=20, ha="right")
            axis.set_title(title)
        figure.suptitle(f"E3 ablation ({tag})")
        save(figure, out, f"e3-ablation-{tag}")


def plot_e4(payloads, out):
    rows = []
    for tag, payload in payloads.items():
        verdict = payload.get("verdict") or {}
        rows.append(
            (
                tag,
                verdict.get("memory_only_exact", False),
                verdict.get("native_memory_exact", False),
                verdict.get("restored_exact", False),
            )
        )
    if not rows:
        return
    figure, axis = plt.subplots(figsize=(5.2, 2.8))
    labels = ["memory-only", "memory-native", "memory+KV"]
    width = 0.8 / max(1, len(rows))
    for index, (tag, *values) in enumerate(rows):
        axis.bar(
            [position + index * width for position in range(len(labels))],
            [1.0 if value else 0.0 for value in values],
            width,
            label=tag,
            color=COLORS[index % len(COLORS)],
        )
        if not values[2]:
            axis.text(
                2 + index * width,
                0.02,
                "n/a",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=7,
            )
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylim(0, 1.15)
    axis.set_ylabel("exact match")
    axis.set_title("E4 fidelity by restore arm")
    axis.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
    )
    save(figure, out, "e4-fidelity")


def plot_e6(payloads, out):
    series = {}
    for tag, payload in payloads.items():
        for model, data in (payload.get("series") or {}).items():
            series[f"{tag}:{Path(model).name}"] = data.get("rows") or []
    series = {name: rows for name, rows in series.items() if rows}
    if not series:
        return
    figure, axis = plt.subplots(figsize=(5.4, 3.2))
    for index, (name, rows) in enumerate(sorted(series.items())):
        label = name.split(":")[0]
        for mode, marker, linestyle in (
            ("kv_prefix", "o", "-"),
            ("memory_native", "s", "--"),
        ):
            points = [row for row in rows if row["mode"] == mode]
            if not points:
                continue
            suffix = "KV" if mode == "kv_prefix" else "memory"
            if mode == "kv_prefix" and all(row["kv_bytes"] == 0 for row in points):
                suffix = "KV (unsupported)"
            axis.plot(
                [row["committed_tokens"] for row in points],
                [max(1, row["memory_bytes"] + row["kv_bytes"]) for row in points],
                marker=marker,
                linestyle=linestyle,
                color=COLORS[index % len(COLORS)],
                label=f"{label} {suffix}",
            )
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("committed tokens")
    axis.set_ylabel("stored bytes")
    axis.set_title("E6 per-session storage")
    axis.legend(frameon=False, fontsize=7)
    save(figure, out, "e6-storage")


def plot_e7(payloads, out):
    for tag, payload in payloads.items():
        runs = payload.get("runs") or []
        if not runs:
            continue
        appends = sorted({run["append"] for run in runs})
        thinks = sorted({run["think_ms"] for run in runs})
        figure, axes = plt.subplots(
            1, len(appends), figsize=(3.0 * len(appends), 2.8), sharey=True
        )
        axes = axes if len(appends) > 1 else [axes]
        for axis, append in zip(axes, appends):
            for index, think in enumerate(thinks):
                points = [
                    run
                    for run in runs
                    if run["append"] == append and run["think_ms"] == think
                ]
                axis.plot(
                    [run["load"] for run in points],
                    [run["goodput"] for run in points],
                    marker="o",
                    color=COLORS[index % len(COLORS)],
                    label=f"think {think} ms",
                )
            axis.set_title(f"append {append}")
            axis.set_xlabel("offered sessions")
        axes[0].set_ylabel("goodput (turns/s)")
        axes[0].legend(frameon=False, fontsize=7)
        figure.suptitle(f"E7 sensitivity ({tag})")
        save(figure, out, f"e7-sensitivity-{tag}")


def plot_e8(payloads, out):
    for tag, payload in payloads.items():
        arms = payload.get("arms") or []
        if not arms:
            continue
        names = [arm["arm"] for arm in arms]
        figure, axis = plt.subplots(figsize=(5.2, 3.0))
        width = 0.35
        for index, key in enumerate(("p50_ms", "p95_ms")):
            axis.bar(
                [position + index * width for position in range(len(names))],
                [arm.get(key, 0.0) for arm in arms],
                width,
                label=key.replace("_ms", ""),
                color=COLORS[index],
            )
        axis.set_xticks(range(len(names)), names)
        axis.set_ylabel("round latency (ms)")
        axis.set_title(f"E8 real trace vs HiCache baseline ({tag})")
        axis.legend(frameon=False)
        save(figure, out, f"e8-trace-baseline-{tag}")


PLOTS = {
    "e1-capacity": plot_e1,
    "e2-crossover": plot_e2,
    "e3-ablation": plot_e3,
    "e4-fidelity": plot_e4,
    "e6-storage": plot_e6,
    "e7-sensitivity": plot_e7,
    "e8-trace-baseline": plot_e8,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default=str(INFERENCE_DIR / "figures"), help="figure directory"
    )
    parser.add_argument("--only", default="", help="render one figure family")
    args = parser.parse_args(argv)
    out = Path(args.out)
    for name, plot in PLOTS.items():
        if args.only and args.only != name:
            continue
        payloads = load(name)
        if not payloads:
            print(f"skip {name}: no tagged latest result")
            continue
        plot(payloads, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
