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


def _create_coordinated_runtime(shapes, config, device):
    from memt_stack.inference.runtime.state.geometry import state_bytes_per_session
    from memt_stack.inference.runtime.state_coordination import CostProfile, StateCoordinator
    from memt_stack.inference.runtime.tenancy import TenantQuota
    from memt_stack.matrix_memory import ResourceBudget, Runtime

    if torch.device(device).type != "cuda":
        raise ValueError("Coordinated native serving requires CUDA")
    geometries = {tuple(shape[-2:]) for shape in shapes.values()}
    if len(geometries) != 1:
        raise ValueError("Coordinated native serving requires uniform Head geometry")
    rows, cols = next(iter(geometries))
    page_bytes = rows * cols * 4
    state_bytes = state_bytes_per_session(shapes)
    # Protected native updates have one input and one output page, aligned
    # to the DevicePool default of 256 bytes, with no managed scratch.
    window_bound = ((page_bytes + 255) // 256) * 256 + page_bytes
    if config.coordinated_hbm_bytes < window_bound:
        raise ValueError("Coordinated HBM cannot hold the input and output Head Pages")
    if any(floor < window_bound for _, floor, _, _ in config.tenants):
        raise ValueError("Each coordinated tenant requires a guaranteed HBM Head window")
    pinned = config.coordinated_pinned_bytes
    if config.coordinated_host_bytes - pinned < 8 * page_bytes:
        raise ValueError("Coordinated Host budget cannot hold the protected pageable window")
    depth = config.coordinated_pipeline_depth
    if depth >= 2 and pinned < 2 * depth * page_bytes:
        raise ValueError(
            "Coordinated multi-slot staging requires two Head Pages of pinned memory per slot")
    if config.coordinated_ssd_bytes < 3 * state_bytes:
        raise ValueError("Coordinated SSD must hold source, destination and staged state")
    budget = ResourceBudget(
        device_bytes=config.coordinated_hbm_bytes,
        host_payload_bytes=config.coordinated_host_bytes,
        pinned_bytes=pinned, storage_bytes=config.coordinated_ssd_bytes,
    )
    # One physical runtime and one entitlement pool, not legacy TenantPool plus
    # external backing. Legacy scalar reserved floor applies to each tier.
    # The runtime's telemetry recorder is shared with the physical ledger so
    # Page/Tile/Transaction events and HBM/Host/SSD claims form one stream.
    store = Runtime.open(device=str(torch.device(device)), budget=budget)
    try:
        coordinator = StateCoordinator(
            {"hbm": budget.device_bytes, "host": (budget.host_payload_bytes - pinned) // 2,
             "ssd": budget.storage_bytes},
            [TenantQuota(tenant, tuple((tier, floor) for tier in ("hbm", "host", "ssd")),
                         borrow_limit_bytes=borrow, borrow_timeout_seconds=timeout)
             for tenant, floor, borrow, timeout in config.tenants],
            CostProfile("coordinated-logical-state-v1", (1,) * 8),
            quantum=max(page_bytes, 1), max_cost=max(16 * state_bytes, 1),
            pinned_bytes=pinned,
        )
    except BaseException:
        store.close()
        raise
    mapping = dict(config.tenant_sessions)
    default = config.tenant_default_id

    def resolve(session):
        return mapping.get(session, default)

    try:
        pool = PagedStatePool(
            shapes, max_sessions_per_rank=config.max_sessions_per_rank,
            max_inflight_commits_per_rank=config.max_inflight_commits_per_rank,
            gpu_slots=gpu_slot_capacity(config), device=device, external_storage=True,
        )
        runtime = MemoryRuntime(
            pool, gmmr_runtime=store, gmmr_page_bytes=page_bytes, gmmr_native=True,
            backing_coordinator=coordinator, tenant_resolver=resolve,
            coordinated_batch=config.coordinated_max_running_requests > 1,
            coordinated_host_vabp=config.coordinated_host_vabp,
            coordinated_resident_query=config.coordinated_resident_query,
            coordinated_head_vabp=config.coordinated_head_vabp,
            coordinated_pipeline_depth=config.coordinated_pipeline_depth,
            coordinated_cot=config.coordinated_cot,
        )
        runtime.coordinated_max_running_requests = config.coordinated_max_running_requests
    except BaseException:
        store.close()
        raise
    runtime._owned_matrix_runtime = store
    atexit.register(runtime.close)
    logger.info(
        "MemT coordinated native state: HBM=%d Host=%d SSD=%d slots=%d "
        "pinned=%d resident=%s head_vabp=%s pipeline_depth=%d cot=%s",
        budget.device_bytes, budget.host_payload_bytes, budget.storage_bytes, pool.capacity,
        pinned, config.coordinated_resident_query, config.coordinated_head_vabp,
        config.coordinated_pipeline_depth, config.coordinated_cot,
    )
    return runtime


def create_state_runtime(shapes, config, device):
    if config.coordinated_native:
        return _create_coordinated_runtime(shapes, config, device)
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
