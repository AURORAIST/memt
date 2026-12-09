"""Run the standalone GMMR conformance example from an installed Wheel."""

import argparse

import numpy as np

from . import AddOperation, AffineOperation, Region, Runtime, SumReducer, __version__


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cpu",
        help="cpu (default), auto, or a CUDA device such as cuda:0. "
             "'auto' probes for CUDA, which imports torch and can take several seconds.",
    )
    args = parser.parse_args(argv)

    source = np.arange(24, dtype=np.float32).reshape(6, 4)
    with Runtime.open(device=args.device) as runtime:
        state = runtime.create_matrix(source)
        with state.snapshot() as original:
            mapped = runtime.map(AffineOperation(2, 1), state, destination=state)
            doubled = runtime.map(AddOperation(), state, state)
            np.testing.assert_array_equal(doubled.handle.read(), (source * 2 + 1) * 2)
            with state.begin_transaction() as tx:
                tx.append(axis=0, data=np.ones((2, 4), dtype=np.float32))
                tx.write(Region((4, 2), (6, 4)), np.full((2, 2), 9, np.float32))
                tx.write_sparse([[0, 0], [7, 3]], [17, 19])
                commit = tx.commit()
            expected = np.vstack((source * 2 + 1, np.ones((2, 4), np.float32)))
            expected[4:6, 2:4] = 9
            expected[0, 0], expected[7, 3] = 17, 19
            np.testing.assert_array_equal(state.read(), expected)
            np.testing.assert_array_equal(state.read(snapshot=original), source)
            total = runtime.reduce(state, SumReducer()).value
            assert total == float(expected.sum(dtype=np.float64))
        print(f"GMMR {__version__} on {runtime.device_pool.device}")
        print(f"Map wrote {mapped.report.candidate_payload_bytes_written} candidate bytes "
              f"and published {mapped.report.published_payload_bytes} bytes")
        print(f"Generation {commit.generation}, shape {state.descriptor().shape}, sum {total}")
        print("STANDALONE RUNTIME A/B/C PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
