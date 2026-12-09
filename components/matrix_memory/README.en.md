# GMMR

GMMR is an algorithm-independent runtime layer for matrix-shaped memory state.
It separates logical matrix and Page semantics from physical Host/HBM storage,
immutable versions, transactions, residency and bounded GPU execution.

**Version:** 2.0.1 · **License:** Apache-2.0

## Install

```bash
python -m pip install gmmr            # CPU (numpy only)
python -m pip install "gmmr[cuda]"    # CUDA via PyTorch
python -m memt_stack.matrix_memory --device cpu           # packaged smoke path
```

## Quickstart

```python
import numpy as np
from memt_stack.matrix_memory import AffineOperation, Runtime

with Runtime.open() as runtime:
    state = runtime.create_matrix(np.arange(16, dtype=np.float32).reshape(4, 4))
    with state.snapshot() as before:
        result = runtime.map(AffineOperation(2, 1), state, destination=state)
        total = runtime.reduce(state).value
        previous_values = state.read(snapshot=before)
    print(total, result.report.commit_seconds)
```

## What it guarantees

- Published `PageVersion` content is immutable; updates create new versions.
- A commit is one atomic compare-and-swap; failures leave the old root intact.
- Snapshots are GC roots, so historical reads are stable.
- Device memory is a fixed-capacity pool guarded by leases and events.
- Resource budgets are explicit; exceeding one fails instead of degrading.

## What it does not do (yet)

Crash consistency, multi-object group publication, automatic decomposition of
arbitrary operators, and an algorithm adapter SPI. Each is designed and
scheduled in [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Documentation

- [Specification](docs/spec/v2.0/MatrixMemory_Specification_v2.0.md)
- [Acceptance matrix](docs/spec/v2.0/Acceptance_Matrix.md)
- [Roadmap](docs/ROADMAP.md)
- [Running system](docs/standalone.md)
- [Chinese README](README.md)

## Development

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python -m pyflakes gmmr
python -m benchmarks --run scan --size-mib 16
```

CUDA is optional; the CPU reference backend must stay semantically equivalent.
