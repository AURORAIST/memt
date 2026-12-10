# 前向请求流程：租约准入、内部 RID 绑定、前缀缓存命名与前向结束结算。

"""Per-request prepare/finish flow."""

import asyncio
from uuid import uuid4

from memt_stack.inference.protocol import (
    MemoryRequest,
    ReceiptStatus,
    SessionError,
    validate_payload,
)
from memt_stack.inference.runtime.config import (
    RETIRE_POLL_SECONDS,
    RETIRE_TIMEOUT_SECONDS,
)


class RequestFlowMixin:
    async def prepare(self, payload):
        self._check_epoch(payload.get("memt_epoch"))
        request = validate_payload(payload, max_prefill_tokens=self.max_prefill_tokens)
        from memt_stack.inference.runtime.features import enabled

        native_radix = enabled("NATIVE_RADIX_CACHE")
        if native_radix and any(
            payload.get(name) is not None
            for name in (
                "positional_embed_overrides",
                "token_type_ids",
                "lora_path",
                "lora_id",
                "extra_key",
            )
        ):
            raise ValueError(
                "Memory prefix namespaces require fixed model inputs and server-assigned extra_key"
            )
        state = self._owned(request.session, payload.get("memt_lease"))
        if payload.get("session_params") and not state.retain_kv:
            raise SessionError("Session was not created with retain_kv")
        ids = payload["input_ids"]
        append = payload.get("memt_append")
        forwarded_ids = None
        if request.operation == "query" and append is not None:
            if not state.retain_kv:
                raise SessionError("Delta continuation requires a retained-KV session")
            self._check_append(state, append)
            full = state.context_ids + list(ids)
            if len(full) > self.max_prefill_tokens:
                raise ValueError(
                    "Continuation exceeds max_prefill_tokens when reconstructing "
                    "the acknowledged prefix"
                )
            state.pending_input = full
            # A primed native session holds the prefix, so only the tail is
            # native work. A restored/reopened one must receive the whole
            # prefix or its positions and restored KV would not line up.
            forwarded_ids = list(ids) if state.kv_primed else full
        elif request.operation == "query" and state.retain_kv:
            prefix = state.context_ids
            if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
                raise SessionError(
                    "KV continuation requires the exact acknowledged token prefix"
                )
            state.pending_input = list(ids)
            # After a restore the native session was reopened, so it must adopt
            # the whole prefix even though the service already knows it.
            forwarded_ids = list(ids[len(prefix) :]) if state.kv_primed else list(ids)
        permit = None
        if self.fairness is not None:
            permit = await self.fairness.acquire(
                self._tenant_sessions.get(request.session, self._default_tenant)
            )
            try:
                state = self._owned(request.session, payload.get("memt_lease"))
            except BaseException:
                self.fairness.release(permit)
                raise
        state.busy = True
        # Never let reused public RIDs authorize an old, still-retiring request.
        internal = MemoryRequest(
            request.session, request.operation, uuid4().hex, length=request.length
        )
        if permit is not None:
            self._admission_permits[internal.rid] = permit
        if request.operation == "query":
            state.active_query = request.rid
            state.active_internal = internal.rid
            state.cancelled_query = None
        try:
            prepared = await self._call(
                state,
                "prepare",
                request.session,
                request_id=internal.rid,
                transaction=payload.get("memt_transaction"),
                receipt=request.nonce,
            )
            cache_key = None
            if native_radix:
                from memt_stack.inference.runtime.session.prefix_cache import cache_namespace

                # Only server-configured tenants may share across sessions.
                # Unassigned sessions receive isolated incarnation namespaces.
                owner = self._tenant_sessions.get(request.session) or (
                    "session:" + request.session + ":" + state.incarnation
                )
                try:
                    cache_key = cache_namespace(
                        self.epoch,
                        state.rank,
                        prepared.get("prefix_cache_identity"),
                        owner=owner,
                        write_nonce=internal.nonce
                        if request.operation == "commit"
                        else None,
                    )
                except (ValueError, AttributeError):
                    await self._call(
                        state, "fence", request.session, request_id=internal.rid
                    )
                    raise SessionError(
                        "Worker did not confirm a valid prefix-cache identity"
                    )
        except BaseException:
            state.busy = False
            state.active_query = state.active_internal = None
            if permit is not None:
                if state.uncertain:
                    state.uncertain_admission = internal.rid
                else:
                    self._release_admission(internal.rid)
            raise
        forwarded = dict(payload)
        forwarded.pop("memt_lease", None)
        forwarded.pop("memt_transaction", None)
        forwarded.pop("memt_epoch", None)
        forwarded.pop("memt_append", None)
        forwarded.update(rid=internal.rid, routed_dp_rank=state.rank)
        if cache_key is not None:
            forwarded["extra_key"] = cache_key
        if forwarded_ids is not None:
            forwarded["input_ids"] = forwarded_ids
        if request.operation == "query" and state.retain_kv:
            forwarded["session_params"] = {"id": request.session}
        return request, internal, state, forwarded

    async def finish(self, request, internal, state, *, success, result=None):
        fenced = False
        try:
            status = await self._call(
                state, "fence", request.session, request_id=internal.rid
            )
            fenced = True
            if (
                success
                and request.operation == "commit"
                and status.get("receipts", {}).get(request.nonce)
                != ReceiptStatus.APPLIED
            ):
                raise SessionError("Commit did not finish; abort this transaction")
            if request.operation == "query" and state.retain_kv:
                # A memory fence retires authorization; native abort cleanup may
                # need another scheduler iteration before releasing KV/Mamba.
                deadline = self.clock() + RETIRE_TIMEOUT_SECONDS
                while True:
                    observation = await self._call(state, "status", request.session)
                    if not observation["kv"]["inflight"]:
                        break
                    if self.clock() >= deadline:
                        state.uncertain = True
                        raise TimeoutError("Native KV retirement timed out")
                    await asyncio.sleep(RETIRE_POLL_SECONDS)
                if success and state.cancelled_query != request.rid:
                    output = (
                        result.get("output_ids") if isinstance(result, dict) else None
                    )
                    if not isinstance(output, list) or any(
                        type(output_token) is not int for output_token in output
                    ):
                        state.uncertain = True
                        raise SessionError("Missing authoritative output token IDs")
                    self._set_context(state, state.pending_input + output, primed=True)
                    result["memt_kv"] = observation["kv"]
                else:
                    # Native abort drops KV and retains old token arrays. Reset
                    # that internal cache context explicitly before full replay,
                    # but keep the pre-turn prefix authoritative so a retry can
                    # still use the delta form.
                    await self._call(state, "kv_reset", request.session)
                    state.kv_primed = False
                state.pending_input.clear()
            if request.operation == "query":
                state.last_query = request.rid
                if state.cancelled_query == request.rid:
                    raise SessionError("Query cancelled by its lease owner")
            return status
        finally:
            state.active_query = state.active_internal = None
            state.busy = False
            if not fenced:
                # Even a correlated refusal is not a retirement receipt.
                state.uncertain = True
            if internal.rid in self._admission_permits:
                if state.uncertain:
                    state.uncertain_admission = internal.rid
                else:
                    self._release_admission(internal.rid)
