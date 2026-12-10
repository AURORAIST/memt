"""CUDA Graph replay proves Resident ReaderLease survives until a real CUDA fence.

Run with:
    pytest -q tests/inference/integration/reader_lease_cuda_replay.py

This test intentionally uses the coordinator/ledger test fixtures for allocation
setup, but the work completion boundary is a real CUDA Event recorded after a
CUDA Graph replay. CPU-only environments skip the test.
"""

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

from memt_stack.inference.runtime.state_coordination import Operation, Owner
from tests.inference.runtime.test_state_coordination import (
    coordinator,
    resident_claim,
    work,
)


def test_reader_lease_is_retained_until_cuda_graph_event_is_synchronized():
    c = coordinator()
    claim, _ = resident_claim(c.physical)
    request_owner = Owner(
        "a",
        "cuda-replay-session",
        "1",
        "cuda-replay-tx",
        "worker",
        "native-query-resident",
        "cuda-replay-state",
        "cuda-replay-request",
    )
    request = Operation(
        request_owner, "cuda-reader-replay", "manifest", "pv", work(4), 0
    )
    c.choose((request,))
    grant = c.authorize_resident(
        request, claim, version_id="pv", revalidated=True
    )
    lease_id = c._reader_leases[grant.grant_id]
    c.start(grant)
    c.submit(grant, 0, work(4))

    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        source = torch.arange(4096, device="cuda", dtype=torch.float32)
        target = torch.empty_like(source)
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            target.copy_(source * 3.0 + 7.0)
        graph.replay()
        completion = torch.cuda.Event()
        completion.record(stream)

    # Recording a device event is not itself proof that its work has completed.
    # The ACTIVE Lease must remain registered until the host confirms the fence.
    assert lease_id in c.physical._reader_index
    assert c.physical._claims[claim].readers[lease_id][1] == "ACTIVE"

    completion.synchronize()
    torch.testing.assert_close(target, source * 3.0 + 7.0)
    c.confirm(grant, 0, work(4))
    c.finish(grant, fenced=True)

    assert lease_id not in c.physical._reader_index
    assert not c.physical._claims[claim].readers
    assert c.physical._claims[claim].state == "active"
    assert c.settle(grant).work == work(4)
