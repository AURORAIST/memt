"""Compare repeated four-session service lifecycles with a two-slot GPU cache."""

import argparse
import json
from pathlib import Path

from state_session_fixture import ServiceStateFixture


def run(url, checkpoint, state_directory):
    fixture = ServiceStateFixture(url, checkpoint, state_directory)
    client = fixture.client
    identity = client._http("/memt/identity", None)
    cycles = []
    names, colors = (
        ("Alice", "Bob", "Carol", "Dana"),
        ("turquoise", "green", "orange", "purple"),
    )
    try:
        for cycle in range(3):
            sessions = [fixture.create(f"-{cycle}-{index}") for index in range(4)]
            snapshots, queries = {}, {}
            # Keep every logical user alive while committing and loading others.
            for index, (session, name, color) in enumerate(
                zip(sessions, names, colors, strict=True)
            ):
                with client.lease(session) as lease:
                    client.commit(
                        session,
                        fixture.formatting.document(
                            f"{name}'s favorite color is {color}."
                        ),
                        lease=lease,
                    )
                    snapshots[str(index)] = fixture.snapshot(session, lease)
            if (
                len({json.dumps(value, sort_keys=True) for value in snapshots.values()})
                != 4
            ):
                raise RuntimeError(
                    "Different logical users did not retain distinct memory"
                )
            for step, index in enumerate((0, 1, 2, 3, 0, 2, 1, 3)):
                with client.lease(sessions[index]) as lease:
                    queries[str(step)] = fixture.query(
                        sessions[index], lease, names[index]
                    )
                    if (
                        fixture.snapshot(sessions[index], lease)
                        != snapshots[str(index)]
                    ):
                        raise RuntimeError("Read-only reload changed a logical memory")
            client.reset(sessions[0])
            with client.lease(sessions[0]) as lease:
                if fixture.snapshot(sessions[0], lease):
                    raise RuntimeError("Reset did not clear memory")
            # Close also has to reclaim an unpublished GPU-dirty Candidate.
            with client.lease(sessions[1]) as lease:
                client.control(
                    sessions[1], "begin", lease=lease, transaction="unfinished"
                )
                client.commit(
                    sessions[1],
                    fixture.formatting.document("Bob now likes blue."),
                    lease=lease,
                    transaction="unfinished",
                )
            fixture.close()
            cycles.append(dict(snapshots=snapshots, queries=queries))
        if any(cycle != cycles[0] for cycle in cycles[1:]):
            raise RuntimeError(
                "Repeated allocation/reclamation changed service results"
            )
        return dict(
            passed=True,
            configuration=identity["state_capacity"],
            cycles=3,
            concurrent_logical_sessions=4,
            scored_queries=24,
            observations=cycles,
        )
    finally:
        fixture.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--state-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    result = run(args.url, args.checkpoint, args.state_directory)
    if (
        args.compare
        and result["observations"]
        != json.loads(args.compare.read_text())["observations"]
    ):
        raise RuntimeError("Host/GPU lifecycle differs from GPU-only service")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Passed: three four-session cycles, 24 scored queries and exact state hashes")


if __name__ == "__main__":
    main()
