# Contributing

Thanks for your interest in GMMR. This project is design-first: a behaviour
change without a corresponding specification clause and acceptance-matrix row
will not be merged.

## Development setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python -m pyflakes gmmr
```

CUDA is optional. CPU tests must pass without PyTorch installed.

## Before opening a pull request

1. Read [`docs/spec/v2.0/MatrixMemory_Specification_v2.0.md`](docs/spec/v2.0/MatrixMemory_Specification_v2.0.md)
   and the milestone design you are implementing.
2. Add or update regression tests. Failure paths need coverage, not just the
   happy path.
3. Update the acceptance matrix row and `CHANGELOG.md` in the same pull request.
4. Keep public API changes additive within a major version. Breaking changes
   require a new milestone and a specification bump.
5. `python -m pyflakes gmmr` must be clean and the full test suite must pass.

## Commit style

Use short imperative subjects, for example:

```text
M4: add journal replay with trailing-record truncation
M1: stop PageCache from spinning when every page is pinned
```

Reference the milestone (`M0`…`M8`) when applicable. Do not mix refactoring
with behaviour changes in one commit.

## Reporting bugs

Open an issue with a minimal reproduction, the exact `memt_stack.matrix_memory.__version__`, and
whether the CPU reference backend or CUDA was used. Security issues follow
[`SECURITY.md`](SECURITY.md) instead.
