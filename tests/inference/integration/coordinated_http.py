"""Real SGLang HTTP acceptance for the serial coordinated state provider.

Three independent sessions, two tenants, actual checkpoint and CUDA server.
HTTP wall times are not pure GPU service time. This is a bounded competition
probe, not a throughput benchmark or proof of starvation freedom.
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

from memt_stack.inference.client import NativeClient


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
    assert snapshot["memt_coordinated_hbm_allocated_bytes"] == 0
    for tier in ("host", "ssd"):
        used = snapshot[f"memt_coordinated_{tier}_actual_bytes"]
        assert used == snapshot[f"memt_coordinated_{tier}_committed_bytes"], (tier, snapshot)
        if closed:
            assert used == 0, (tier, snapshot)


def run(url, checkpoint):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    ids = tokenizer.encode("Please give a brief answer about the stored number.", add_special_tokens=False)
    names = ("a1", "a2", "b1")
    clients = {name: NativeClient(url, api_key=os.environ.get("MEMT_API_KEY")) for name in names}
    rows = []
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
                    client.request(name, "commit", ids, max_new_tokens=0, lease=lease, transaction=txn)
            else:
                txn = "rollback-probe"
                client.control(name, "begin", lease=lease, transaction=txn)
                try:
                    client.request(name, "commit", ids, max_new_tokens=0, lease=lease, transaction=txn)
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

        with ThreadPoolExecutor(max_workers=3) as executor:
            for round_index in range(3):
                barrier = threading.Barrier(3)
                pending = [executor.submit(job, name, round_index, barrier) for name in names]
                for future in pending:
                    row = future.result(timeout=360)
                    assert row["output_ids"] == expected[row["session"]], row
                    rows.append(row)
                assert_drained(metrics(url))
        active = metrics(url)
        assert active["memt_fair_peak_active"] >= 2, active
        for tenant in ("a", "b"):
            key = f'memt_ready_selected_total{{tenant="{tenant}"}}'
            assert active[key] - before.get(key, 0) > 0, active
            assert active[f'memt_coordinated_service_credits{{tenant="{tenant}"}}'] > 0
        # Distinguish HTTP overlap from actual contention in the ready queue.
        assert active["memt_ready_peak_waiting_requests"] >= 2, active
        assert active["memt_ready_peak_waiting_tenants"] >= 2, active
        assert active["memt_coordinated_ssd_committed_bytes"] > 0
    finally:
        for name in reversed(created):
            clients[name].close(name)
    final = metrics(url)
    assert_drained(final, closed=True)
    return {"scope": "real HTTP, serial worker, 3 sessions, 2 tenants",
            "passed": True, "rows": rows, "before": before,
            "active": active, "after_close": final,
            "abort_preserved_query_output": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = run(args.url.rstrip("/"), args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
