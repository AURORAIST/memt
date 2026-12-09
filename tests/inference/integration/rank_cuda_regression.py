"""Validate two CUDA rank processes on one GPU using Gloo control collectives.

Run rank zero in the launcher process and rank one in one child process.
The fixture exercises real checkpoint Reader/Writer kernels and serving control
hooks. CPU Gloo carries metadata while both ranks own separate CUDA state.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.distributed as dist
from rank_cuda_fixture import RankCudaFixture

from memt_stack.inference.protocol import CapacityError, SessionError, TransactionStatus
from memt_stack.inference.runtime.rank.agreement import WorkerGroupLost


def worker(options, directory, rank, recovery):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(directory / f"group-{recovery}").as_uri(),
        timeout=timedelta(seconds=45),
    )
    fixture = RankCudaFixture(
        options.checkpoint, directory, rank, dist.group.WORLD, options.state_layout
    )
    check = TestCase()
    fixture.command("create")
    fixture.command("begin", transaction="t")
    sessions, runtime = fixture.sessions, fixture.runtime
    if recovery:
        fixture.command(
            "import", transaction="t", file="confirmed.safetensors", encoding="test"
        )
        fixture.command("publish", transaction="t")
        fixture.forward("restored-query", query=True)
        fixture.close()
    else:
        acquire = runtime.residency.acquire

        def refuse(*args, **kwargs):
            if rank:
                raise CapacityError("injected rank admission failure")
            return acquire(*args, **kwargs)

        with (
            patch.object(runtime.residency, "acquire", refuse),
            check.assertRaises(CapacityError),
        ):
            fixture.forward("denied")
        check.assertFalse(runtime.residency.pins._active)
        fixture.command("fence")
        fixture.command("abort", transaction="t")
        fixture.command("begin", transaction="t")
        published = sessions.sessions["a"]
        with check.assertRaises(SessionError):
            fixture.forward("partial", fail=True)
        check.assertEqual(sessions.status("a")["status"], TransactionStatus.ABORTED)
        check.assertEqual(sessions.sessions["a"], published)
        fixture.command("begin", transaction="t")
        fixture.forward("committed")
        fixture.command("publish", transaction="t")
        fixture.forward("published-query", query=True)
        fixture.command("export", file="confirmed.safetensors", encoding="test")
        dist.barrier()
        fixture.command("begin", transaction="t")
        fixture.forward("lost-publication")
        apply = sessions.commit_publish

        def lose_worker(*args):
            old = apply(*args)
            if rank:
                os._exit(0)
            return old

        with (
            patch.object(sessions, "commit_publish", lose_worker),
            check.assertRaises(WorkerGroupLost),
        ):
            fixture.command("publish", transaction="t")
        with check.assertRaises(WorkerGroupLost):
            fixture.command("status")
        fixture.close()
    # Results are saved before destroying the process group to make failures visible.
    (directory / f"rank-{rank}-{recovery}.json").write_text(
        json.dumps(fixture.observations)
    )
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--state-layout", choices=("contiguous", "paged"), default="contiguous"
    )
    parser.add_argument("--rank", type=int, choices=(0, 1))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--recovery", action="store_true")
    options = parser.parse_args()
    if options.rank is not None:
        worker(options, options.directory, options.rank, options.recovery)
        return
    with tempfile.TemporaryDirectory(prefix="memt-rank-cuda-") as path:
        directory = Path(path)
        for recovery in (False, True):
            argv = [
                sys.executable,
                __file__,
                "--checkpoint",
                str(options.checkpoint.resolve()),
                "--output",
                str(options.output.resolve()),
                "--directory",
                str(directory),
                "--rank",
                "1",
                "--state-layout",
                options.state_layout,
            ]
            if recovery:
                argv.append("--recovery")
            process = subprocess.Popen(argv)
            try:
                worker(options, directory, 0, recovery)
                if process.wait(timeout=60) != 0:
                    raise RuntimeError("Rank one failed")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=15)
        original = json.loads((directory / "rank-0-False.json").read_text())
        restored = [
            json.loads((directory / f"rank-{r}-True.json").read_text()) for r in (0, 1)
        ]
        check = TestCase()
        for result in restored:
            check.assertEqual(
                original["published-query"]["hashes"],
                result["restored-query"]["hashes"],
            )
        check.assertNotEqual(
            restored[0]["restored-query"]["slot"], restored[1]["restored-query"]["slot"]
        )
        report = dict(
            passed=True,
            gpu_count=1,
            rank_processes=2,
            control_backend="gloo",
            state_device="cuda",
            state_layout=options.state_layout,
            checkpoint=str(options.checkpoint),
            covered=[
                "admission rejection",
                "partial layer failure and global abort",
                f"{options.state_layout} write equals dense reference",
                "two-phase publish",
                "worker exit after pointer swap",
                "restart and snapshot restore",
            ],
            observations=dict(before_failure=original, restored=restored),
            sglang_tensor_parallel_forward_verified=False,
        )
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            "Passed two CUDA ranks on one GPU, including worker loss and snapshot restore"
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
