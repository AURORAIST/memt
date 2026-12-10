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


def test_reader_lease_is_quarantined_when_cuda_completion_is_unknown():
    c = coordinator()
    claim, _ = resident_claim(c.physical)
    request_owner = Owner(
        "a",
        "cuda-unknown-session",
        "1",
        "cuda-unknown-tx",
        "worker",
        "native-query-resident",
        "cuda-unknown-state",
        "cuda-unknown-request",
    )
    request = Operation(
        request_owner, "cuda-reader-unknown", "manifest", "pv", work(4), 0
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
            target.copy_(source * 5.0 - 2.0)
        graph.replay()
        completion = torch.cuda.Event()
        completion.record(stream)

    # Simulate loss of host-side completion evidence, not a malformed kernel.
    # The device work may finish, but the coordinator is not allowed to infer it.
    with pytest.raises(RuntimeError, match="completion not confirmed"):
        c.finish(grant, fenced=False)

    assert lease_id in c.physical._reader_index
    assert c.physical._claims[claim].readers[lease_id][1] == "UNKNOWN"
    assert c.physical._claims[claim].state == "quarantine"
    with pytest.raises(RuntimeError):
        c.physical.request_retirement(claim)
    with pytest.raises(RuntimeError):
        c.physical.release_reader(lease_id, fence_confirmed=True)

    # Drain the test's CUDA stream for process hygiene; this does not recover
    # the coordinator's lost fence evidence or clear its quarantine.
    completion.synchronize()
    torch.testing.assert_close(target, source * 5.0 - 2.0)
    assert lease_id in c.physical._reader_index


def test_two_cuda_replays_share_resident_until_both_lane_fences():
    from memt_stack.inference.runtime.state_coordination import RetirementReceipt
    from tests.inference.runtime.test_state_coordination import group_op, prepared

    c = coordinator()
    resident, _ = resident_claim(c.physical)
    a = group_op("a", "cuda-shared-a", 0)
    b_owner = Owner(
        "a",
        "cuda-shared-session-b",
        "1",
        "cuda-shared-b",
        "worker",
        "native-update",
        "cuda-shared-state-b",
        "cuda-shared-request-b",
    )
    b = Operation(
        b_owner, "cuda-shared-b", "snapshot-cuda-shared-b",
        "tile", work(12), 1
    )
    group = c.choose_group((a, b))
    assert group.operations == (a, b)

    aw, awk = prepared(c.physical, a.owner)
    bw, bwk = prepared(c.physical, b.owner)
    ga, gb = group.authorize({
        a: ((aw,), (("pv", resident),), (), True),
        b: ((bw,), (("pv", resident),), (), True),
    })
    assert len(c.physical._claims[resident].readers) == 2
    group.start()
    group.submit(ga, 0, work(12))
    group.submit(gb, 0, work(12))

    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    graphs = (torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph())
    completions = []
    outputs = []
    for index, (stream, graph) in enumerate(zip(streams, graphs)):
        with torch.cuda.stream(stream):
            source = torch.full(
                (2048,), float(index + 2), device="cuda", dtype=torch.float32
            )
            target = torch.empty_like(source)
            stream.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                target.copy_(source * (index + 3.0) + 1.0)
            graph.replay()
            event = torch.cuda.Event()
            event.record(stream)
        completions.append(event)
        outputs.append((source, target, index))

    # Fence lane A only. Lane B's reader must remain ACTIVE on the shared page.
    completions[0].synchronize()
    source_a, target_a, _ = outputs[0]
    torch.testing.assert_close(target_a, source_a * 3.0 + 1.0)
    group.confirm(ga, 0, work(5))
    group.finish(ga, fenced=True)
    c.physical.retire(RetirementReceipt(aw, a.owner, awk, True))
    assert group.settle(ga).work == work(5)
    assert len(c.physical._claims[resident].readers) == 1
    remaining_lease = next(iter(c.physical._claims[resident].readers.values()))
    assert remaining_lease[1] == "ACTIVE"
    with pytest.raises(RuntimeError, match="still in use"):
        c.physical.request_retirement(resident)

    completions[1].synchronize()
    source_b, target_b, _ = outputs[1]
    torch.testing.assert_close(target_b, source_b * 4.0 + 1.0)
    group.confirm(gb, 0, work(7))
    group.finish(gb, fenced=True)
    c.physical.retire(RetirementReceipt(bw, b.owner, bwk, True))
    assert group.settle(gb).work == work(7)
    assert not c.physical._claims[resident].readers
    assert c.snapshot()["state"] == "idle"
