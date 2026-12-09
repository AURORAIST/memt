"""Resident prefix reuse is explicit, bounded and separated by owner/content."""

from types import SimpleNamespace

import pytest

from memt_stack.inference.runtime.session.prefix_cache import (
    cache_namespace,
    validate_configuration,
)
from memt_stack.inference.runtime.state.host_transitions import (
    begin_host_write,
    complete_host_write,
)
from memt_stack.inference.runtime.state.transitions import (
    begin_external_write,
    complete_external_write,
)
from memt_stack.inference.runtime.state.types import (
    PhysicalHostSlotLease,
    PhysicalSlotLease,
    StateHandle,
    StateRecord,
)


def configuration(**changes):
    return SimpleNamespace(
        **dict(
            disable_radix_cache=False,
            disable_overlap_schedule=True,
            chunked_prefill_size=-1,
            tp_size=1,
            dp_size=1,
            ep_size=1,
            enable_hierarchical_cache=False,
            enable_streaming_session=False,
            page_size=1,
            mamba_radix_cache_strategy="extra_buffer",
            mamba_cache_chunk_size=64,
            mamba_track_interval=4096,
            context_length=2048,
            linear_attn_prefill_backend="triton",
            linear_attn_decode_backend="triton",
            max_mamba_cache_size=32,
            radix_cache_backend=None,
            **changes,
        )
    )


def test_valid_resident_configuration_and_server_owner_isolation():
    validate_configuration(configuration(), "memt-qwen35-adapted", {})
    identity = dict(origin=[1, 7], memory_read=True)
    assert cache_namespace("engine", 0, identity, owner="user-a") != cache_namespace(
        "engine", 0, identity, owner="user-b"
    )
    assert cache_namespace("engine", 0, identity, owner="user-a") == cache_namespace(
        "engine", 0, identity, owner="user-a"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("disable_radix_cache", True),
        ("disable_overlap_schedule", False),
        ("chunked_prefill_size", 128),
        ("tp_size", 2),
        ("dp_size", 2),
        ("ep_size", 2),
        ("enable_hierarchical_cache", True),
        ("enable_streaming_session", True),
        ("page_size", 16),
        ("mamba_radix_cache_strategy", "no_buffer"),
        ("max_mamba_cache_size", None),
        ("max_mamba_cache_size", 0),
        ("radix_cache_backend", "custom"),
        ("mamba_cache_chunk_size", 32),
        ("mamba_track_interval", 256),
        ("mamba_track_interval", 4097),
        ("context_length", None),
        ("context_length", 0),
        ("linear_attn_prefill_backend", "flashinfer"),
        ("linear_attn_decode_backend", "cutedsl"),
    ],
)
def test_unsupported_execution_combinations_reject_at_start(field, value):
    args = configuration()
    setattr(args, field, value)
    with pytest.raises(ValueError):
        validate_configuration(args, "memt-qwen35-adapted", {})


def test_unvalidated_model_and_streaming_memory_reject():
    with pytest.raises(ValueError):
        validate_configuration(configuration(), "memt-qwen2-adapted", {})
    for runtime in [dict(host_state_capacity=4), dict(matrix_hbm_bytes=1 << 20)]:
        with pytest.raises(ValueError):
            validate_configuration(configuration(), "memt-qwen35-adapted", runtime)


def test_host_and_external_writes_advance_content_identity():
    host = StateRecord(
        StateHandle(10),
        content_version=3,
        host_slot=PhysicalHostSlotLease(0, 1),
        host_version=3,
    )
    op = begin_host_write(host)
    complete_host_write(host, op, has_memory=True)
    assert host.content_origin == (10, 4)
    external = StateRecord(
        StateHandle(20),
        content_version=5,
        external_slot=PhysicalSlotLease(0, 1),
        external_version=5,
    )
    op = begin_external_write(external)
    complete_external_write(external, op, has_memory=True)
    assert external.content_origin == (20, 6)
