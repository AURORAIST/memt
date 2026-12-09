# 进程内运行指标：计数器、延迟直方图与按需计算的实时 gauge。

"""Process-local counters and bounded latency histograms for the memory runtime.

The worker mutates them on its control thread while forwards run, so updates take
a short lock. Export renders Prometheus text directly from a snapshot; there is no
background reporter and no dependency on a metrics client library.
"""

import threading

BUCKETS_MS = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
)


def _render_name(name, labels):
    if not labels:
        return name
    body = ",".join(f'{key}="{value}"' for key, value in labels.items())
    return f"{name}{{{body}}}"


class RuntimeMetrics:
    def __init__(self, *, buckets_ms=BUCKETS_MS):
        self.buckets_ms = tuple(buckets_ms)
        self._counters = {}
        self._histograms = {}
        self._lock = threading.Lock()

    def increment(self, name, value=1, **labels):
        if type(value) is not int or value < 0:
            raise ValueError("Counter increments must be nonnegative integers")
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + value

    def observe_ms(self, name, value_ms):
        value = float(value_ms)
        if value < 0:
            raise ValueError("Histogram observations must be nonnegative")
        with self._lock:
            entry = self._histograms.get(name)
            if entry is None:
                entry = {
                    "buckets": [0] * len(self.buckets_ms),
                    "count": 0,
                    "sum": 0.0,
                }
                self._histograms[name] = entry
            for index, bound in enumerate(self.buckets_ms):
                if value <= bound:
                    entry["buckets"][index] += 1
            entry["count"] += 1
            entry["sum"] += value

    def counters(self):
        with self._lock:
            return {
                _render_name(name, dict(labels)): value
                for (name, labels), value in self._counters.items()
            }

    def histograms(self):
        with self._lock:
            return {
                name: {
                    "count": entry["count"],
                    "sum_ms": entry["sum"],
                    "buckets": {
                        str(bound): count
                        for bound, count in zip(self.buckets_ms, entry["buckets"])
                    },
                }
                for name, entry in self._histograms.items()
            }

    def snapshot(self, gauges=None):
        return {
            "counters": self.counters(),
            "histograms": self.histograms(),
            "gauges": dict(gauges or {}),
        }


def _with_labels(name, **labels):
    if not labels:
        return name
    body = ",".join(f'{key}="{value}"' for key, value in labels.items())
    if "{" in name:
        base, rest = name.split("{", 1)
        return f"{base}{{{body},{rest}"
    return f"{name}{{{body}}}"


def render_prometheus(snapshot, *, rank=None):
    """Render one worker snapshot; ``rank`` labels multi-rank deployments."""
    labels = {} if rank is None else {"rank": rank}
    lines = []
    for name, value in sorted(snapshot.get("counters", {}).items()):
        lines.append(f"# TYPE {name.split('{')[0]} counter")
        lines.append(f"{_with_labels(name, **labels)} {value}")
    for name, entry in sorted(snapshot.get("histograms", {}).items()):
        lines.append(f"# TYPE {name} histogram")
        for bound, count in entry["buckets"].items():
            lines.append(f"{name}_bucket{{{_labels({'le': bound}, labels)}}} {count}")
        lines.append(
            f"{name}_bucket{{{_labels({'le': '+Inf'}, labels)}}} {entry['count']}"
        )
        lines.append(f"{_with_labels(f'{name}_sum', **labels)} {entry['sum_ms']}")
        lines.append(f"{_with_labels(f'{name}_count', **labels)} {entry['count']}")
    for name, value in sorted(snapshot.get("gauges", {}).items()):
        metric = name if name.startswith("memt_") else f"memt_{name}"
        lines.append(f"# TYPE {metric} gauge")
        lines.append(f"{_with_labels(metric, **labels)} {value}")
    return "\n".join(lines) + "\n"


def _labels(primary, extra):
    merged = {**primary, **extra}
    return ",".join(f'{key}="{value}"' for key, value in merged.items())
