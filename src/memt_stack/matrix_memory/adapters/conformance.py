"""Conformance suite for adapters: ``python -m memt_stack.matrix_memory.adapters.conformance``."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from ..core.descriptor import LayoutDescriptor, MatrixDescriptor
from ..core.region import Region
from ..core.runtime import Runtime
from ..errors import AdapterLoadError
from .contract import MemoryDescriptor
from .registry import load


@dataclass(frozen=True)
class ConformanceCheck:
    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class ConformanceReport:
    adapter: str
    version: str
    checks: tuple[ConformanceCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    def failures(self) -> tuple[ConformanceCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)

    def summary(self) -> str:
        total = len(self.checks)
        passed = sum(check.passed for check in self.checks)
        lines = [f"adapter {self.adapter} {self.version}: {passed}/{total} checks passed"]
        for check in self.checks:
            mark = "PASS" if check.passed else "FAIL"
            suffix = f" — {check.detail}" if check.detail else ""
            lines.append(f"  [{mark}] {check.name}{suffix}")
        return "\n".join(lines)


def _descriptor(shape, page_shape, dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


def _check(name, function):
    try:
        detail = function()
    except Exception as exc:
        return ConformanceCheck(name, False, f"{type(exc).__name__}: {exc}")
    return ConformanceCheck(name, True, "" if detail is None else str(detail))


class _FailingOperation:
    workspace_bytes = 0

    def process_tile(self, inputs, output, workspace, tile, stream):
        raise RuntimeError("conformance failure injection")


def run_conformance(
    adapter, *, device="cpu", matrix_shape=(8, 8), page_shape=(4, 4)
) -> ConformanceReport:
    """Run every conformance item against one adapter instance."""
    runtime = Runtime.open(device=device)
    name = str(getattr(adapter, "name", "unknown"))
    version = str(getattr(adapter, "version", "unknown"))
    try:
        data = np.arange(
            int(np.prod(matrix_shape)), dtype=np.float32
        ).reshape(matrix_shape)
        base = runtime.create_matrix(_descriptor(matrix_shape, page_shape), data)
        try:
            contract = adapter.open(base)
        except Exception as exc:
            return ConformanceReport(
                adapter=name, version=version,
                checks=(ConformanceCheck(
                    "open", False, f"{type(exc).__name__}: {exc}"
                ),),
            )
        try:
            checks = _run_checks(runtime, contract, data, matrix_shape, base)
        finally:
            adapter.close()
        return ConformanceReport(adapter=name, version=version, checks=tuple(checks))
    finally:
        runtime.close()


def _run_checks(runtime, contract, data, matrix_shape, base):
    def check_describe():
        memory = contract.describe(base)
        if not isinstance(memory, MemoryDescriptor):
            raise TypeError("describe() must return a MemoryDescriptor")
        concrete = memory.matrix_descriptor()
        if concrete.shape != tuple(matrix_shape):
            raise ValueError("declared shape differs from the managed matrix")
        return f"shape={memory.shape} candidates={len(memory.page_shape_candidates)}"

    def source_matrix():
        memory = contract.describe(base)
        return runtime.create_matrix(memory.matrix_descriptor(), data)

    def check_read_write():
        source = source_matrix()
        snapshot = source.snapshot()
        try:
            actual = source.read(snapshot=snapshot)
        finally:
            snapshot.close()
        if not np.array_equal(actual, data):
            raise ValueError("read/write roundtrip is not bit-exact")
        return "bit-exact"

    def map_operators():
        return tuple(op for op in contract.operators() if op.kind == "map")

    def check_map():
        checked = 0
        for operator in map_operators():
            if operator.reference is None:
                raise ValueError(
                    f"map operator {operator.name!r} declares no NumPy reference"
                )
            source = source_matrix()
            result = runtime.map(operator.build(), source)
            expected = np.asarray(operator.reference((data,)))
            np.testing.assert_allclose(
                result.handle.read(), expected,
                rtol=operator.numerical.rtol, atol=operator.numerical.atol,
            )
            checked += 1
        return f"{checked} map operator(s)"

    def check_reduce():
        checked = 0
        for operator in contract.operators():
            if operator.kind != "reduce":
                continue
            if operator.reference is None:
                raise ValueError(
                    f"reduce operator {operator.name!r} declares no NumPy reference"
                )
            source = source_matrix()
            result = runtime.reduce(source, operator.build())
            expected = operator.reference((data,))
            if not np.isclose(
                float(result.value), float(expected),
                rtol=max(operator.numerical.rtol, 0.0) or 1e-12,
                atol=max(operator.numerical.atol, 0.0) or 1e-12,
            ):
                raise ValueError(
                    f"reduce {operator.name!r} returned {result.value}, expected {expected}"
                )
            checked += 1
        return f"{checked} reduce operator(s)"

    def check_decomposition():
        memory = contract.describe(base)
        budget = runtime.budget
        for operator in contract.operators():
            shape = operator.decomposition.tile_shape(memory, budget)
            if len(shape) != len(memory.shape):
                raise ValueError(f"tile shape rank mismatch for {operator.name!r}")
            if any(dim <= 0 for dim in shape):
                raise ValueError(f"non-positive tile shape for {operator.name!r}")
        return "tile shapes valid"

    def check_update_modes():
        memory = contract.describe(base)
        concrete = memory.matrix_descriptor()
        dtype = np.dtype(concrete.dtype)
        exercised = 0
        for mode in sorted(memory.update_modes):
            handle = runtime.create_matrix(concrete, data.astype(dtype))
            expected = data.astype(dtype).copy()
            if mode == "overwrite":
                expected = np.full(concrete.shape, 3, dtype=dtype)
                transaction = handle.begin_transaction()
                transaction.overwrite(expected)
                transaction.commit()
            elif mode == "append":
                chunk = np.full((1,) + concrete.shape[1:], 5, dtype=dtype)
                expected = np.concatenate([expected, chunk], axis=0)
                transaction = handle.begin_transaction()
                transaction.append(0, chunk)
                transaction.commit()
            elif mode == "region":
                expected[(slice(0, 2),) * concrete.rank] = 7
                transaction = handle.begin_transaction()
                transaction.write(
                    Region((0, 0), (2, 2)),
                    np.full((2, 2), 7, dtype=dtype),
                )
                transaction.commit()
            elif mode == "sparse":
                expected[(0, 0)] = 9
                expected[(1, 1)] = 8
                transaction = handle.begin_transaction()
                transaction.write_sparse(
                    np.array([[0, 0], [1, 1]]),
                    np.array([9, 8], dtype=dtype),
                )
                transaction.commit()
            elif mode == "resize":
                shape = (concrete.shape[0] + 1,) + concrete.shape[1:]
                padded = np.zeros(shape, dtype=dtype)
                padded[(slice(0, concrete.shape[0]),) * concrete.rank] = expected
                expected = padded
                transaction = handle.begin_transaction()
                transaction.resize(shape)
                transaction.commit()
            else:  # pragma: no cover - contract validation rejects these
                raise ValueError(f"unknown update mode {mode!r}")
            if not np.array_equal(handle.read(), np.asarray(expected, dtype=dtype)):
                raise ValueError(f"update mode {mode!r} produced wrong values")
            exercised += 1
        return f"{exercised} update mode(s)"

    def check_dynamic_update():
        from .update import UpdateExecutionOptions

        checked = 0
        for operator in contract.operators():
            if operator.kind != "update":
                continue
            if operator.reference is None:
                raise ValueError(f"update operator {operator.name!r} declares no NumPy reference")
            if operator.input_count < 1:
                raise ValueError("update operator must include the destination base")
            memory = contract.describe(base)
            concrete = memory.matrix_descriptor()
            initial = np.asarray(data, dtype=concrete.dtype)
            operands = tuple(initial.copy() for _ in range(operator.input_count))
            expected = np.asarray(operator.reference(tuple(x.copy() for x in operands)))
            for schedule in ("fifo", "vabp", "ve-vabp"):
                for depth in (1, 2):
                    handle = runtime.create_matrix(concrete, operands[0])
                    sources = tuple(runtime.create_matrix(concrete, x) for x in operands[1:])
                    with handle.snapshot() as old:
                        result = runtime.execute_update(
                            handle, operator, sources=sources,
                            options=UpdateExecutionOptions(schedule=schedule, pipeline_depth=depth),
                        )
                        actual = handle.read()
                        if actual.shape != expected.shape or actual.dtype != expected.dtype:
                            raise ValueError("update output shape or dtype differs from reference")
                        np.testing.assert_allclose(actual, expected,
                            rtol=operator.numerical.rtol, atol=operator.numerical.atol)
                        np.testing.assert_array_equal(handle.read(snapshot=old), operands[0])
                        if result.commit.cleanup_errors:
                            raise ValueError(f"update cleanup errors: {result.commit.cleanup_errors}")
                    checked += 1
        return f"{checked} dynamic update schedule/depth case(s)"

    def check_snapshot_stability():
        memory = contract.describe(base)
        handle = runtime.create_matrix(memory.matrix_descriptor(), data)
        snapshot = handle.snapshot()
        try:
            transaction = handle.begin_transaction()
            transaction.overwrite(np.zeros(memory.shape, dtype=np.dtype(memory.dtype)))
            transaction.commit()
            if not np.array_equal(handle.read(snapshot=snapshot), data):
                raise ValueError("old Snapshot changed after an update")
        finally:
            snapshot.close()
        return "old Snapshot stable"

    def check_budget():
        memory = contract.describe(base)
        for operator in map_operators():
            declared = operator.resource.workspace_for(operator.decomposition.tile_shape(
                memory, runtime.budget
            ))
            result = runtime.map(operator.build(), source_matrix())
            observed = result.report.workspace_bytes_per_tile
            if observed > declared:
                raise ValueError(
                    f"workspace {observed} exceeds declared {declared} for {operator.name!r}"
                )
        return "workspace within declared bound"

    def check_failure_rollback():
        def snapshot_state():
            stats = runtime.stats()
            return (
                runtime.object_store.count(),
                stats.page_version_count,
                stats.manifest_count,
                stats.pending_page_version_count,
            )

        source = source_matrix()
        before = snapshot_state()
        try:
            runtime.map(_FailingOperation(), source)
        except Exception:
            pass
        else:
            raise ValueError("a failing operator must raise")
        after = snapshot_state()
        if after[0] != before[0]:
            raise ValueError("a failing operator published its output")
        # Object count alone hides leaked Pages, Manifests and pending versions.
        # Counts may drop because an execution reclaims older unreachable data,
        # so only growth is a leak.
        leaked = [
            f"{name}: {old} -> {new}"
            for name, old, new in zip(
                ("page_versions", "manifests", "pending_page_versions"),
                before[1:],
                after[1:],
            )
            if new > old
        ]
        if leaked:
            raise ValueError(
                "a failing operator leaked metadata: " + ", ".join(leaked)
            )
        return "no output or metadata published"

    def check_no_hidden_allocations():
        memory = contract.describe(base)
        tolerance = (
            runtime.device_pool.alignment if runtime.device_pool is not None else 1
        )
        for operator in map_operators():
            declared = operator.resource.workspace_for(
                operator.decomposition.tile_shape(memory, runtime.budget)
            )
            source = source_matrix()
            runtime.map(operator.build(), source)
            runtime.collect_garbage()
            steady = runtime.metrics()["device.allocated_bytes"]
            peak_before = runtime.metrics()["device.peak_allocated_bytes"]
            runtime.map(operator.build(), source)
            runtime.collect_garbage()
            metrics = runtime.metrics()
            after = metrics["device.allocated_bytes"]
            if after > steady + declared + tolerance:
                raise ValueError(
                    f"{operator.name!r} grows steady-state device bytes by "
                    f"{after - steady}"
                )
            # A transient allocation that is released before the steady-state
            # measurement is still a hidden allocation, so bound the peak too.
            peak_growth = metrics["device.peak_allocated_bytes"] - peak_before
            if peak_growth > declared + tolerance:
                raise ValueError(
                    f"{operator.name!r} peaks at {peak_growth} device bytes, "
                    f"declared workspace is {declared}"
                )
        return "steady-state and peak device bytes within declared workspace"

    return [
        _check("describe", check_describe),
        _check("read_write", check_read_write),
        _check("map", check_map),
        _check("reduce", check_reduce),
        _check("decomposition", check_decomposition),
        _check("update_modes", check_update_modes),
        *([_check("dynamic_update", check_dynamic_update)]
          if any(op.kind == "update" for op in contract.operators()) else []),
        _check("snapshot_stability", check_snapshot_stability),
        _check("budget", check_budget),
        _check("failure_rollback", check_failure_rollback),
        _check("no_hidden_allocations", check_no_hidden_allocations),
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m memt_stack.matrix_memory.adapters.conformance",
        description="Run the GMMR adapter conformance suite.",
    )
    parser.add_argument("--adapter", required=True, help="adapter entry-point name")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    try:
        adapter = load(args.adapter)
    except AdapterLoadError:
        if args.adapter != "reference":
            raise
        from .reference import ReferenceAdapter

        adapter = ReferenceAdapter()
    report = run_conformance(adapter, device=args.device)
    print(report.summary())
    return 0 if report.passed else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
