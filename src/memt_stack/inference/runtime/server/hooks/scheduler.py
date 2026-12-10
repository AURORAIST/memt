# 安装调度器上的 MemT 控制、准入与可选查询调度钩子。

"""Scheduler control/admission hooks."""

from memt_stack.inference import require_sglang


def install_scheduler_hooks():
    """Pinned control, admission and opt-in query scheduling hooks."""
    require_sglang()
    import json

    from sglang.srt.managers.io_struct import AbortReq, GetInternalStateReqOutput
    from sglang.srt.managers.scheduler import Scheduler

    from memt_stack.inference.protocol import SessionError, is_memt_rid
    from memt_stack.inference.runtime.rank.control import dispatch_rank_control
    from memt_stack.inference.runtime.server.control import PREFIX

    if getattr(Scheduler, "_memt_control_installed", False):
        return
    from memt_stack.inference.runtime.server.shutdown import install_state_shutdown

    install_state_shutdown(Scheduler)
    from memt_stack.inference.runtime.execution.query_coalescing import (
        config_from_env,
        install_query_coalescing,
    )
    from memt_stack.inference.runtime.features import overlap_phases

    coalescing = config_from_env()
    if coalescing is not None:
        install_query_coalescing(Scheduler, coalescing)
    prefill, decode = overlap_phases()
    if prefill or decode:
        from memt_stack.inference.runtime.execution.decode_overlap import install_phase_overlap

        install_phase_overlap(Scheduler, prefill=prefill, decode=decode)
    native_control = Scheduler.get_internal_state
    native_generate = Scheduler.handle_generate_request

    def control(self, request):
        if not (request.rid or "").startswith(PREFIX):
            return native_control(self, request)
        envelope = json.loads(request.rid[len(PREFIX) :])
        rank = self.ps.dp_rank or 0
        result = {"rank": rank, "ok": True, "result": None}
        if rank == envelope["rank"]:
            try:
                result["result"] = dispatch_rank_control(self, envelope, request.rid)
            except (ValueError, SessionError, OSError) as error:
                result.update(
                    ok=False, error=str(error), error_type=type(error).__name__
                )
        return GetInternalStateReqOutput(rid=request.rid, internal_state=result)

    def generate(self, request, *args, **kwargs):
        if is_memt_rid(request.rid):
            prepared = (
                self.tp_worker.model_runner.model.memt_runtime.worker_sessions.requests
            )
            if request.rid not in prepared:
                return AbortReq(rid=request.rid)
        return native_generate(self, request, *args, **kwargs)

    Scheduler.get_internal_state = control
    Scheduler.handle_generate_request = generate
    from memt_stack.inference.runtime.server.fairness import install_tenant_ready_scheduler

    install_tenant_ready_scheduler(Scheduler)
    Scheduler._memt_control_installed = True
