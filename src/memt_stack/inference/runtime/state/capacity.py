# 启动前静态容量规划：按会话数、并发提交数与预算算出槽位和张量字节。

"""Static capacity planning for the GPU and Host state tiers.

GPU-only pools reserve one slot per session plus one per in-flight commit.
Host residency uses its configured physical GPU slots independently of the
logical session count. Check both tiers against their allocation budgets.
"""

from dataclasses import asdict, dataclass

from memt_stack.inference.protocol import CapacityError
from memt_stack.inference.runtime.state.geometry import head_pages, state_bytes_per_session

GIB = 1 << 30


@dataclass(frozen=True)
class CapacityReport:
    state_bytes_per_session: int
    sessions: int
    materialized: int
    inflight_commits: int
    gpu_slots: int
    gpu_slots_declared: bool
    gpu_bytes: int
    host_slots: int
    host_bytes: int
    staging_bytes: int
    gpu_budget_bytes: int | None
    host_budget_bytes: int | None
    state_layout: str = "paged"
    cow_reserve_slots: int = 0
    pages_per_session: int = 0
    gpu_pages: int = 0
    gpu_metadata_bytes: int = 0
    gpu_alignment_bytes: int = 0

    def as_dict(self):
        return asdict(self)

    @property
    def gpu_utilization(self):
        if not self.gpu_budget_bytes:
            return None
        return self.gpu_bytes / self.gpu_budget_bytes

    @property
    def host_utilization(self):
        if not self.host_budget_bytes:
            return None
        return (self.host_bytes + self.staging_bytes) / self.host_budget_bytes

    def problems(self):
        issues = []
        if self.gpu_budget_bytes is not None and self.gpu_bytes > self.gpu_budget_bytes:
            issues.append(
                f"GPU state pool needs {self.gpu_bytes} bytes "
                f"({self.gpu_slots} slots) but the budget is {self.gpu_budget_bytes}"
            )
        if (
            self.host_budget_bytes is not None
            and self.host_bytes + self.staging_bytes > self.host_budget_bytes
        ):
            issues.append(
                f"Host state pool needs {self.host_bytes} bytes "
                f"({self.host_slots} slots) plus {self.staging_bytes} staging "
                f"but the budget is {self.host_budget_bytes}"
            )
        return issues

    def require(self):
        issues = self.problems()
        if issues:
            raise CapacityError("; ".join(issues))
        return self


def plan_capacity(
    layer_shapes,
    *,
    sessions,
    inflight_commits,
    materialized=None,
    host_slots=0,
    gpu_slots=None,
    state_layout="paged",
    staging_bytes=0,
    gpu_budget_bytes=None,
    host_budget_bytes=None,
):
    """Compute the worst-case slot and byte demand for one worker rank."""
    if type(sessions) is not int or sessions < 1:
        raise ValueError("Capacity planning requires at least one session")
    if materialized is None:
        materialized = sessions
    if type(materialized) is not int or not 1 <= materialized <= sessions:
        raise ValueError(
            "Materialized states must be between one and the session count"
        )
    if type(inflight_commits) is not int or inflight_commits < 1:
        raise ValueError("Capacity planning requires at least one commit slot")
    if type(host_slots) is not int or host_slots < 0:
        raise ValueError("Host slot count must be a nonnegative integer")
    if type(staging_bytes) is not int or staging_bytes < 0:
        raise ValueError("Staging bytes must be a nonnegative integer")
    state_bytes = state_bytes_per_session(layer_shapes)
    declared = gpu_slots is not None
    if not declared:
        gpu_slots = materialized + inflight_commits
    if type(gpu_slots) is not int or gpu_slots < 1:
        raise ValueError("GPU slot count must be a positive integer")
    pages, alignment, metadata = 0, 0, 0
    if state_layout not in ("paged", "contiguous"):
        raise ValueError("Unknown state layout")
    physical_slots = gpu_slots + inflight_commits
    pages, payload, aligned = head_pages(layer_shapes)
    if state_layout == "contiguous":
        aligned = payload
    alignment = physical_slots * (aligned - payload)
    metadata = physical_slots * pages * 8
    gpu_bytes = physical_slots * aligned + metadata
    return CapacityReport(
        state_bytes_per_session=state_bytes,
        sessions=sessions,
        materialized=materialized,
        inflight_commits=inflight_commits,
        gpu_slots=gpu_slots,
        gpu_slots_declared=declared,
        gpu_bytes=gpu_bytes,
        host_slots=host_slots,
        host_bytes=host_slots * state_bytes,
        staging_bytes=staging_bytes,
        gpu_budget_bytes=gpu_budget_bytes,
        host_budget_bytes=host_budget_bytes,
        state_layout=state_layout,
        pages_per_session=pages,
        gpu_pages=pages * physical_slots,
        cow_reserve_slots=inflight_commits,
        gpu_metadata_bytes=metadata,
        gpu_alignment_bytes=alignment,
    )


def format_report(report):
    """Human-readable single-block summary for startup logs and the CLI."""
    source = (
        "declared physical"
        if report.gpu_slots_declared
        else f"{report.materialized} materialized states + {report.inflight_commits} commits"
    )
    lines = [
        f"state per session: {report.state_bytes_per_session} bytes "
        f"({report.state_bytes_per_session / GIB:.3f} GiB)",
        f"logical sessions: {report.sessions} "
        f"(upper bound; empty sessions hold no bytes)",
        f"GPU: {report.gpu_slots} slots ({source}) "
        f"= {report.gpu_bytes} bytes ({report.gpu_bytes / GIB:.3f} GiB)",
        f"Host: {report.host_slots} slots = {report.host_bytes} bytes "
        f"({report.host_bytes / GIB:.3f} GiB)",
        f"Host staging: {report.staging_bytes} bytes",
        f"COW reserve: {report.cow_reserve_slots} full-state page sets (included in GPU bytes)",
    ]
    if report.pages_per_session:
        lines.append(
            f"GPU pages: {report.gpu_pages}, address table={report.gpu_metadata_bytes} bytes, alignment={report.gpu_alignment_bytes} bytes"
        )
    if report.gpu_utilization is not None:
        lines.append(f"GPU budget use: {report.gpu_utilization:.1%}")
    if report.host_utilization is not None:
        lines.append(f"Host budget use: {report.host_utilization:.1%}")
    return "\n".join(lines)
