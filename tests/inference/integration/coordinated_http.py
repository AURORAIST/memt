"""Real SGLang HTTP acceptance for the serial coordinated state provider.

Three independent sessions, two tenants, actual checkpoint and CUDA server.
HTTP wall times are not pure GPU service time. This is a bounded competition
probe, not a throughput benchmark or proof of starvation freedom.
"""
import argparse
import json
import math
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

from memt_stack.inference.client import NativeClient
from memt_stack.inference.client.native import MemTClientError
from memt_stack.inference.runtime.server.fairness import fairness_report


def metrics(url):
    headers = {}
    if os.environ.get("MEMT_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["MEMT_API_KEY"]
    with urllib.request.urlopen(urllib.request.Request(url + "/memt/metrics", headers=headers),
                                timeout=180) as response:
        body = response.read().decode()
    result = {}
    for line in body.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        key, value = line.rsplit(None, 1)
        key = re.sub(r'\{rank="0"\}', "", key)
        key = key.replace('{rank="0",', "{")
        result[key] = float(value)
    return result


def assert_drained(snapshot, *, closed=False):
    assert snapshot["memt_fair_active"] == snapshot["memt_fair_queued"] == 0
    assert snapshot["memt_coordinated_idle"] == 1
    assert snapshot["memt_coordinated_frozen"] == 0
    # Resident-query mode deliberately keeps immutable replicas between
    # requests; require the HBM allocation to equal that tracked residency
    # instead of demanding an empty pool.
    resident = snapshot.get("memt_u4_resident_bytes", 0.0)
    if resident:
        assert snapshot["memt_coordinated_hbm_allocated_bytes"] == resident
    else:
        assert snapshot["memt_coordinated_hbm_allocated_bytes"] == 0
    assert snapshot["memt_coordinated_prepared_writers"] == 0
    assert snapshot["memt_fair_uncertain_active"] == 0
    for tier in ("host", "ssd"):
        used = snapshot[f"memt_coordinated_{tier}_actual_bytes"]
        assert used == snapshot[f"memt_coordinated_{tier}_committed_bytes"], (tier, snapshot)
        if closed:
            assert used == 0, (tier, snapshot)


def run(url, checkpoint, *, joint=False, rounds=None):
    if rounds is None:
        rounds = 8 if joint else 3
    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be positive")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer.encode("Please give a brief answer about the stored number.", add_special_tokens=False)
    names = ("a1", "a2", "b1")
    clients = {name: NativeClient(url, api_key=os.environ.get("MEMT_API_KEY")) for name in names}
    rows = []
    resource_samples = []
    rebuild_commits = 0
    # Extended competition must exercise actual publication and reclamation,
    # not merely repeat reads of three unchanged objects.
    extended = joint and rounds >= 100
    created = []
    started = time.monotonic()
    before = metrics(url)
    assert_drained(before, closed=True)

    def query(name, tokens=4):
        return clients[name].query(name, ids, max_new_tokens=tokens,
                                   sampling={"temperature": 0})["output_ids"]

    def write(name, ids, *, abort=False):
        client = clients[name]
        with client.lease(name) as lease:
            if not abort:
                with client.transaction(name, lease=lease) as txn:
                    client.request(name, "commit", ids, max_new_tokens=0,
                                   lease=lease, transaction=txn)
            else:
                txn = "rollback-probe"
                client.control(name, "begin", lease=lease, transaction=txn)
                try:
                    client.request(name, "commit", ids, max_new_tokens=0,
                                   lease=lease, transaction=txn)
                finally:
                    client.control(name, "abort", lease=lease, transaction=txn)

    try:
        for index, name in enumerate(names):
            clients[name].create_session(name)
            created.append(name)
            write(name, tokenizer.encode(f"Store number {17 + index}.", add_special_tokens=False))
        expected = {name: query(name) for name in names}
        # A private write that has completed GPU work must not become visible.
        write("a1", tokenizer.encode("Replace the number with 99.", add_special_tokens=False), abort=True)
        assert query("a1") == expected["a1"]
        assert query("b1") == expected["b1"]

        def job(name, round_index, barrier):
            barrier.wait(timeout=30)
            t0 = time.monotonic()
            value = query(name, tokens=4)
            return dict(session=name, tenant="b" if name == "b1" else "a",
                        round=round_index, start_seconds=t0 - started,
                        wall_ms=(time.monotonic() - t0) * 1000, output_ids=value)

        stable_ssd = metrics(url)["memt_coordinated_ssd_actual_bytes"]

        def rebuild(name):
            client = clients[name]
            with client.lease(name) as lease:
                client.control(name, "reset", lease=lease)
            index = names.index(name)
            write(name, tokenizer.encode(f"Store number {17 + index}.", add_special_tokens=False))

        with ThreadPoolExecutor(max_workers=3) as executor:
            for round_index in range(rounds):
                if extended:
                    # Rebuild identical published states each round. Independent
                    # tenant commits may share a forward; the third session is
                    # rebuilt afterwards to respect two candidate slots.
                    futures = [executor.submit(rebuild, name) for name in ("a1", "b1")]
                    for future in futures:
                        future.result(timeout=360)
                    rebuild("a2")
                    rebuild_commits += len(names)
                barrier = threading.Barrier(3)
                pending = [executor.submit(job, name, round_index, barrier) for name in names]
                for future in pending:
                    row = future.result(timeout=360)
                    assert row["output_ids"] == expected[row["session"]], row
                    rows.append(row)
                sample = metrics(url)
                assert_drained(sample)
                require_ssd = sample["memt_coordinated_ssd_actual_bytes"]
                if extended:
                    assert require_ssd == stable_ssd, (round_index, stable_ssd, require_ssd)
                resource_samples.append({
                    "round": round_index, "ssd_bytes": require_ssd,
                    "host_bytes": sample["memt_coordinated_host_actual_bytes"],
                    "hbm_bytes": sample["memt_coordinated_hbm_allocated_bytes"],
                    "prepared_writers": sample["memt_coordinated_prepared_writers"],
                    "uncertain_permits": sample["memt_fair_uncertain_active"],
                })
        # Exercise the public cancellation protocol on an in-flight request.
        # min_new_tokens prevents an early EOS from making this an idle-only test.
        cancel_client = clients["a1"]
        cancelled_rid = "memt|a1|query|u37-cancel"
        with cancel_client.lease("a1") as lease:
            with ThreadPoolExecutor(max_workers=2) as executor:
                pending = executor.submit(
                    cancel_client.request, "a1", "query", ids,
                    lease=lease, nonce="u37-cancel", max_new_tokens=128,
                    sampling={"temperature": 0, "min_new_tokens": 128},
                )
                deadline = time.monotonic() + 15
                while not cancel_client.control("a1", "inspect")["busy"]:
                    if pending.done() or time.monotonic() >= deadline:
                        raise AssertionError("Cancellation probe never observed an active request")
                    time.sleep(0.01)
                peer = executor.submit(query, "b1")
                result = cancel_client.control("a1", "cancel", lease=lease, request_id=cancelled_rid)
                assert result["status"] == "cancelled"
                try:
                    pending.result(timeout=180)
                except MemTClientError:
                    pass
                else:
                    raise AssertionError("Cancelled request unexpectedly succeeded")
                assert peer.result(timeout=360) == expected["b1"]
        assert query("a1") == expected["a1"]
        assert_drained(metrics(url))
        if joint:
            # Two independent private writes may now coexist. Each published
            # result is compared to that session's own serial replay.
            # 先在 barrier 之前完成 lease/transaction 两条控制请求，
            # 确保 barrier 之后真正并发发出的是两个 commit POST，而不是
            # 被控制面往返错开。
            update_ids = {name: tokenizer.encode(
                              f"Remember joint update {name}.",
                              add_special_tokens=False)
                          for name in ("a1", "b1")}
            barrier = threading.Barrier(2)

            def joint_write(name):
                client = clients[name]
                with client.lease(name) as lease:
                    with client.transaction(name, lease=lease) as txn:
                        barrier.wait(timeout=30)
                        client.request(name, "commit", update_ids[name],
                                       max_new_tokens=0, lease=lease,
                                       transaction=txn)

            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(joint_write, name) for name in update_ids]
                for future in futures:
                    future.result(timeout=360)
            joint_outputs = {name: query(name) for name in update_ids}
            for name in update_ids:
                client = clients[name]
                with client.lease(name) as lease:
                    client.control(name, "reset", lease=lease)
                index = names.index(name)
                write(name, tokenizer.encode(f"Store number {17 + index}.", add_special_tokens=False))
                write(name, update_ids[name])
                assert query(name) == joint_outputs[name], name
            assert query("a2") == expected["a2"]
            assert_drained(metrics(url))
        active = metrics(url)
        # 在线公平性证据：租户服务计数来自真实请求路径，不依赖 pytest 记录。
        # a 有两个会话、b 只有一个；按会话归一化后才能比较服务量。
        session_counts = {
            tenant: sum(name.startswith(tenant) for name in names)
            for tenant in ("a", "b")
        }
        fairness = fairness_report(
            before, active, sessions_by_tenant=session_counts
        )
        assert set(fairness["served_by_tenant"]) >= {"a", "b"}, fairness
        assert fairness["total_served"] >= 2 * rounds, fairness
        assert fairness["drained"], fairness
        if joint:
            assert active.get("memt_coordinated_batch_layers_total", 0) > 0, active
            assert active.get("memt_coordinated_batch_samples_total", 0) >= 2, active
            # 真实 HTTP 请求路径上的双 Grant 组选择证据：两个提交在同一个
            # forward 中由同一个 GrantGroup 选中并执行。
            lanes = active.get("memt_u4_grant_group_lanes_total", 0)
            assert lanes >= 2, (
                "HTTP joint writes never formed a dual-Grant group",
                lanes, active.get("memt_coordinated_batch_kind_total"),
            )
            assert active.get("memt_u4_grant_group_layers_total", 0) > 0, active
            assert (
                active.get("memt_u4_grant_group_dual_layers_total", 0)
                - before.get("memt_u4_grant_group_dual_layers_total", 0)
                > 0
            ), ("no layer selected two lanes", active)
            # 组内租户构成：两个不同租户各自至少被选中一层。
            group_tenants = {
                key.split('tenant="', 1)[1].split('"', 1)[0]: value - before.get(key, 0)
                for key, value in active.items()
                if key.startswith("memt_u4_grant_group_tenant_layers_total")
            }
            assert sum(1 for delta in group_tenants.values() if delta > 0) >= 2, (
                "dual-Grant group did not span two tenants", group_tenants
            )
        assert active["memt_fair_peak_active"] >= 2, active
        for tenant in ("a", "b"):
            key = f'memt_ready_selected_total{{tenant="{tenant}"}}'
            assert active[key] - before.get(key, 0) > 0, active
            assert active[f'memt_coordinated_service_credits{{tenant="{tenant}"}}'] > 0
        # Distinguish HTTP overlap from actual contention in the ready queue.
        assert active["memt_ready_peak_waiting_requests"] >= 1, active
        assert active["memt_ready_peak_competing_tenants"] >= 2, active
        assert active["memt_coordinated_ssd_committed_bytes"] > 0
    finally:
        for name in reversed(created):
            clients[name].close(name)
    final = metrics(url)
    assert_drained(final, closed=True)
    latency = {}
    for tenant in ("a", "b"):
        values = sorted(row["wall_ms"] for row in rows if row["tenant"] == tenant)
        latency[tenant] = {
            "requests": len(values),
            # 客户端为非流式接口，只能测得整请求墙钟（TTLT）。
            "ttlt_p50_ms": values[math.ceil(len(values) * 0.50) - 1],
            "ttlt_p95_ms": values[math.ceil(len(values) * 0.95) - 1],
            "ttlt_p99_ms": values[math.ceil(len(values) * 0.99) - 1],
        }
    elapsed = time.monotonic() - started
    goodput = len(rows) / elapsed if elapsed > 0 else 0.0
    group_tenant_delta = {}
    if joint:
        prefix = "memt_u4_grant_group_tenant_layers_total"
        for key, value in active.items():
            if not key.startswith(prefix):
                continue
            tenant = key.split('tenant="', 1)[1].split('"', 1)[0]
            group_tenant_delta[tenant] = value - before.get(key, 0)
    return {"scope": "real HTTP, joint worker" if joint else "real HTTP, serial worker",
            "git_sha": os.environ.get("GITHUB_SHA"), "run_id": os.environ.get("GITHUB_RUN_ID"),
            "rounds": rounds, "latency_by_tenant": latency,
            "goodput_requests_per_second": goodput,
            "latency_definition": (
                "ttlt = full request wall time; ttft/tbt require a streaming "
                "client and are not measured by this probe"
            ),
            "rebuild_commits": rebuild_commits, "resource_samples": resource_samples,
            "stable_ssd_bytes": stable_ssd,
            "sessions": 3, "tenants": 2, "joint_forward_required": joint,
            "grant_group_layers": active.get("memt_u4_grant_group_layers_total", 0),
            "grant_group_lanes": active.get("memt_u4_grant_group_lanes_total", 0),
            "grant_group_pages": active.get("memt_u4_grant_group_pages_total", 0),
            "grant_group_tenant_layers": group_tenant_delta,
            "grant_group_dual_layers": active.get(
                "memt_u4_grant_group_dual_layers_total", 0) - before.get(
                "memt_u4_grant_group_dual_layers_total", 0),
            "grant_group_async_dma_layers": active.get(
                "memt_u4_grant_group_async_dma_layers_total", 0),
            "fairness": fairness,
            "passed": True, "rows": rows, "before": before,
            "active": active, "after_close": final,
            "abort_preserved_query_output": True,
            "online_cancel_preserved_both_tenants": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--joint", action="store_true")
    p.add_argument("--rounds", type=int, default=None)
    args = p.parse_args()
    rounds = args.rounds
    if rounds is None and args.joint and os.environ.get("MEMT_CI_SOAK_ROUNDS"):
        rounds = int(os.environ["MEMT_CI_SOAK_ROUNDS"])
    report = run(args.url.rstrip("/"), args.checkpoint, joint=args.joint, rounds=rounds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
