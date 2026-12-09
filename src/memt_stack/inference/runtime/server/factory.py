"""Allocate the explicitly configured pools and attach worker shutdown cleanup."""

import atexit
import logging
from dataclasses import replace
from pathlib import Path

import torch

from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.matrix.page_table import metadata_budget_bytes
from memt_stack.inference.runtime.residency.config import (
    gpu_slot_capacity,
    materialized_state_capacity,
)
from memt_stack.inference.runtime.state.capacity import format_report, plan_capacity
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig
from memt_stack.inference.runtime.state.paged import PagedStatePool

logger = logging.getLogger(__name__)


def _device_budget(device):
    """Total device memory is the ceiling a single worker rank may plan against."""
    if torch.device(device).type != "cuda":
        return None
    return torch.cuda.mem_get_info(device)[1]


def _tenant_pool(config):
    """Build the opt-in tenant gate; ``tenants`` empty keeps single-tenant mode."""
    if not config.tenants:
        return None
    from memt_stack.inference.runtime.tenancy import Resource, TenantPool, TenantQuota

    categories = (
        Resource.HBM,
        Resource.HOST,
        Resource.STAGING,
        Resource.CANDIDATE,
        Resource.DOUBLE_BUFFER,
        Resource.METADATA,
        Resource.QUARANTINE,
    )
    pool = TenantPool(
        {category: config.tenant_budget_bytes for category in categories},
        quotas=[
            TenantQuota(
                tenant_id,
                reserved=tuple((category, reserved) for category in categories),
                borrow_limit_bytes=borrow_limit,
                borrow_timeout_seconds=timeout,
            )
            for tenant_id, reserved, borrow_limit, timeout in config.tenants
        ],
        default_tenant=config.tenant_default_id,
    )
    for session_id, tenant_id in config.tenant_sessions:
        pool.bind_session(session_id, tenant_id)
    return pool


def create_state_runtime(shapes, config, device):
    host = None
    backing = config.host_state_backing or None
    if backing and torch.distributed.is_initialized():
        backing = str(Path(backing) / f"rank-{torch.distributed.get_rank()}")
    if config.host_state_capacity:
        host = HostStatePool(
            shapes,
            config=HostPoolConfig(
                config.host_state_capacity,
                config.host_state_max_bytes,
                config.host_state_reserve_bytes,
                backing_path=backing,
            ),
        )
    report = plan_capacity(
        shapes,
        sessions=config.max_sessions_per_rank,
        inflight_commits=config.max_inflight_commits_per_rank,
        materialized=materialized_state_capacity(config),
        host_slots=host.capacity if host is not None else 0,
        # Host residency and explicit GPU-only slots own a physical slot count;
        # otherwise slots derive from materialized states plus in-flight commits.
        gpu_slots=(
            gpu_slot_capacity(config)
            if host is not None or config.gpu_state_slots is not None
            else None
        ),
        state_layout=config.state_layout,
        staging_bytes=host.staging_nbytes if host is not None else 0,
        gpu_budget_bytes=_device_budget(device),
        host_budget_bytes=config.host_state_max_bytes if host is not None else None,
    )
    if config.matrix_hbm_bytes:
        report = replace(
            report,
            gpu_bytes=config.matrix_hbm_bytes,
            host_bytes=report.gpu_bytes + metadata_budget_bytes(report.gpu_pages),
            staging_bytes=2 * config.matrix_buffers * config.matrix_window_bytes,
            host_budget_bytes=config.matrix_host_bytes,
        )
    logger.info("MemT capacity plan:\n%s", format_report(report))
    report.require()
    gpu = PagedStatePool(
        shapes,
        max_sessions_per_rank=config.max_sessions_per_rank,
        max_inflight_commits_per_rank=config.max_inflight_commits_per_rank,
        device=device,
        gpu_slots=gpu_slot_capacity(config),
        backend_layout=config.state_layout,
        matrix_hbm_bytes=config.matrix_hbm_bytes,
        matrix_host_bytes=config.matrix_host_bytes,
        matrix_window_bytes=config.matrix_window_bytes,
        matrix_buffers=config.matrix_buffers,
    )
    gpu.matrix_max_tokens = config.matrix_max_tokens
    runtime = MemoryRuntime(gpu, host_pool=host, tenancy=_tenant_pool(config))
    atexit.register(runtime.close)
    logger.info(
        "MemT state capacity: mode=%s GPU slots=%d bytes=%d Host slots=%d bytes=%d "
        "pinned staging bytes=%d host backing=%s",
        "host_gpu" if host is not None else "gpu_only",
        gpu.capacity,
        gpu.nbytes,
        host.capacity if host is not None else 0,
        host.nbytes if host is not None else 0,
        host.staging_nbytes if host is not None else 0,
        (host.config.backing_path or "dram") if host is not None else "none",
    )
    return runtime
