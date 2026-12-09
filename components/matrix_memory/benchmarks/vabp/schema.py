"""Versioned raw sample format and append-only publication."""
import json
from pathlib import Path
from statistics import median, quantiles

SCHEMA_VERSION = 1


def save_sample(path, sample):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize first; never silently overwrite a prior trial.
    payload = json.dumps(sample, indent=2, sort_keys=True, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def summarize(values):
    if not values:
        raise ValueError("no successful samples")
    q = quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return {"count": len(values), "median": median(values), "iqr": q[2] - q[0],
            "min": min(values), "max": max(values)}
