"""Private collaboration points shared by internal modules.

Nothing in this module is public API. Centralising cross-module access keeps
the public surface honest: if a helper here changes, every caller is audited in
one place instead of scattered private attribute access.
"""

from __future__ import annotations


def host_window(runtime):
    """Return the pageable Host window in bytes (``None`` without a budget)."""
    return runtime._host_window


def build_map_plan(executor, descriptors, output, operation, pipeline_depth=1):
    return executor._build_map_plan(
        descriptors, output, operation, pipeline_depth=pipeline_depth
    )


def build_reduce_plan(executor, descriptor, reducer):
    return executor._build_reduce_plan(descriptor, reducer)


def check_metadata_room(runtime, requested):
    runtime._check_metadata_room(requested)


def check_storage_room(runtime, requested):
    runtime._check_storage_room(requested)


def staged_store(transaction):
    return transaction._staged_pages


def executor_uses_cuda(executor):
    return executor._torch is not None
