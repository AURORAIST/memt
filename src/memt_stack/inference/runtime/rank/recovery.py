"""Verify the exact replica payload used to restore a worker group."""

import hashlib

from memt_stack.inference.runtime.state.snapshot import import_state


def import_replica_snapshot(runtime, handle, filename, options):
    digest = hashlib.sha256()

    def fingerprint(tensors):
        # Hash the validated CPU tensors already mapped by this particular open.
        for layer, tensor in sorted(tensors.items()):
            digest.update(str(layer).encode("ascii") + b"\0")
            digest.update(memoryview(tensor.numpy()).cast("B"))

    return runtime.ranks.run(
        "restore snapshot",
        lambda: import_state(
            runtime.worker_sessions.states,
            handle,
            filename,
            verify_contents=fingerprint,
            **options,
        ),
        signature=lambda result: (result, digest.digest()),
        mutating=True,
    )
