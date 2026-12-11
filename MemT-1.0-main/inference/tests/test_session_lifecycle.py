import json
import unittest
from dataclasses import asdict
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

from memt_sglang.client.native import NativeClient
from memt_sglang.protocol import MemoryRequest, ReceiptStatus, SessionError
from memt_sglang.runtime.admission import MemoryRequestMiddleware
from memt_sglang.runtime.config import RuntimeConfig
from memt_sglang.runtime.control import WorkerControl
from memt_sglang.runtime.service import SessionService
from test_memory_method import runtime


class NativeCache:
    def __init__(self):
        self.slots = {}


class NativeController:
    def __init__(self, cache):
        self.cache = cache
        self.sessions = {}
        self.fail_open = False
        self.closes = 0

    def __contains__(self, session):
        return session in self.sessions

    def get(self, session):
        return self.sessions.get(session)

    def open(self, request):
        if self.fail_open:
            self.fail_open = False
            return SimpleNamespace(success=False)
        self.sessions[request.session_id] = SimpleNamespace(
            _inflight=False, close_on_finish=False
        )
        return SimpleNamespace(success=True)

    def close(self, request):
        self.closes += 1
        session = request.session_id
        native = self.sessions[session]
        if native._inflight:
            native.close_on_finish = True
        else:
            del self.sessions[session]
            self.cache.slots.pop(session, None)


class SessionLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        streaming = ModuleType("sglang.srt.session.streaming_session")
        vars(streaming).update(
            StreamingSession=NativeCache, MEMT_LIFECYCLE_API_VERSION=1
        )
        self.streaming = streaming
        io = ModuleType("sglang.srt.managers.io_struct")
        vars(io).update(
            OpenSessionReqInput=SimpleNamespace,
            CloseSessionReqInput=SimpleNamespace,
            AbortReq=SimpleNamespace,
        )
        modules = patch.dict(
            "sys.modules", {streaming.__name__: streaming, io.__name__: io}
        )
        modules.start()
        self.addCleanup(modules.stop)
        self.runtime = runtime()
        self.cache = NativeCache()
        self.native = NativeController(self.cache)
        self.aborted = []
        model = SimpleNamespace(memt_runtime=self.runtime)
        scheduler = SimpleNamespace(
            tree_cache=self.cache,
            session_controller=self.native,
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)),
            abort_request=lambda request: self.aborted.append(request.rid),
        )
        self.worker = WorkerControl(scheduler)
        self.events = []
        identity = {
            "memt_runtime": asdict(RuntimeConfig(max_sessions_per_rank=2)),
            "max_prefill_tokens": 16,
            "chunk_tokens": 16,
        }
        self.service = SessionService(lambda: self, identity, dp_size=1)

    async def call(self, rank, action, **payload):
        result = self.worker.dispatch({"action": action, **payload})
        self.events.append((action, result))
        if action == "close" and result["status"] == "closing":
            session = payload["session"]
            self.assertIn(session, self.service.sessions)
            self.assertIn(session, self.runtime.pool.sessions)
            self.native.sessions[session]._inflight = False
        return result

    async def control(self, action, **payload) -> dict[str, Any]:
        result = await self.service.control(
            {"action": action, "session": "s", **payload}
        )
        assert isinstance(result, dict)
        return result

    async def create(self, retain_kv):
        await self.control("create", retain_kv=retain_kv)
        return (await self.control("acquire"))["lease"]

    async def test_retained_close_waits_for_native_and_is_idempotent(self):
        lease = await self.create(True)
        self.cache.slots["s"] = object()
        self.native.sessions["s"]._inflight = True
        rid = MemoryRequest("s", "query", "active").rid
        self.runtime.worker_sessions.prepare(rid)
        self.assertEqual(await self.control("close", lease=lease), {"status": "closed"})
        self.assertEqual(self.aborted, [rid])
        self.assertNotIn("s", self.cache.slots)
        self.assertNotIn("s", self.runtime.pool.sessions)
        self.assertEqual(
            self.events[-2:],
            [
                ("close", {"status": "closing"}),
                ("close", {"status": "closed"}),
            ],
        )
        self.assertEqual(
            self.worker.dispatch({"action": "close", "session": "s"}),
            {"status": "closed"},
        )
        self.assertEqual(self.native.closes, 2)

    async def test_memory_only_session_and_lost_close_ack(self):
        lease = await self.create(False)
        self.assertNotIn("s", self.native)
        original = self.call

        async def drop_ack(*args, **kwargs):
            await original(*args, **kwargs)
            raise TimeoutError

        self.call = drop_ack
        with self.assertRaises(TimeoutError):
            await self.control("close", lease=lease)
        self.assertIn("s", self.service.sessions)
        self.call = original
        await self.control("close", lease=lease)
        self.assertEqual(await self.control("close", lease=lease), {"status": "closed"})
        self.assertEqual(self.runtime.pool.free_slots, 3)
        self.assertEqual(self.native.closes, 0)
        new_lease = await self.create(False)
        self.assertNotEqual(new_lease, lease)
        with self.assertRaisesRegex(SessionError, "valid session lease"):
            await self.control("close", lease=lease)

    async def test_client_retries_close_with_existing_lease(self):
        calls = []

        def transport(payload):
            calls.append(payload)
            if payload["action"] == "acquire":
                return {"lease": "lease"}
            if len(calls) == 2:
                raise TimeoutError
            return {"status": "closed"}

        client = NativeClient("http://localhost", control_transport=transport)
        with self.assertRaises(TimeoutError):
            client.close("s")
        self.assertEqual(client.close("s"), {"status": "closed"})
        self.assertEqual(
            [call["action"] for call in calls], ["acquire", "close", "close"]
        )
        self.assertEqual(calls[1]["lease"], calls[2]["lease"])

    async def test_reset_and_failed_publish_preserve_memory_and_allow_retry(self):
        lease = await self.create(True)
        pool = self.runtime.pool
        slot = pool.sessions["s"]
        pool.storage[0][slot].fill_(9)
        self.cache.slots["s"] = object()
        await self.control("kv_reset", lease=lease)
        self.assertNotIn("s", self.cache.slots)
        self.assertIn("s", self.service.sessions)
        self.assertEqual(pool.storage[0][slot].item(), 9)
        await self.control("begin", lease=lease, transaction="txn")
        sessions = self.runtime.worker_sessions
        candidate = sessions.transactions["s"].slot
        pool.storage[0][candidate].fill_(17)
        self.native.fail_open = True
        with self.assertRaises(SessionError):
            await self.control("publish", lease=lease, transaction="txn")
        self.assertNotIn("s", self.native)
        self.assertEqual(pool.sessions["s"], slot)
        self.assertEqual(sessions.transactions["s"].slot, candidate)
        self.assertEqual(pool.storage[0][candidate].item(), 17)
        await self.control("publish", lease=lease, transaction="txn")
        self.assertIn("s", self.native)
        self.assertEqual(pool.storage[0][pool.sessions["s"]].item(), 17)

    async def test_request_correlation_and_retained_prompt(self):
        lease = await self.create(True)
        request_id = MemoryRequest("s", "query", "public").rid
        payload = {
            "memt_lease": lease,
            "memt_epoch": self.service.epoch,
            "input_ids": [1, 2],
            "sampling_params": {"max_new_tokens": 1},
            "rid": request_id,
        }
        req, first, state, forwarded = await self.service.prepare(payload)
        self.assertIn(first.rid, self.runtime.worker_sessions.requests)
        self.assertEqual(forwarded["session_params"], {"id": "s"})
        await self.service.finish(
            req, first, state, success=True, result={"output_ids": [3]}
        )
        with self.assertRaisesRegex(SessionError, "acknowledged token prefix"):
            await self.service.prepare(dict(payload, input_ids=[1, 2, 9, 4]))
        req, second, state, forwarded = await self.service.prepare(
            dict(payload, input_ids=[1, 2, 3, 4])
        )
        self.assertNotEqual(first.rid, second.rid)
        self.assertEqual(forwarded["input_ids"], [4])
        await self.service.finish(req, second, state, success=False)
        await self.control("begin", lease=lease, transaction="txn")
        payload.update(
            rid=MemoryRequest("s", "commit", "c", length=2).rid,
            memt_transaction="txn",
            sampling_params={"max_new_tokens": 0},
        )
        req, internal, state, forwarded = await self.service.prepare(payload)
        self.assertNotIn("session_params", forwarded)
        with self.assertRaisesRegex(SessionError, "Commit did not finish"):
            await self.service.finish(req, internal, state, success=True)
        self.assertEqual(
            (await self.control("status", lease=lease))["receipts"]["c"],
            ReceiptStatus.ABORTED,
        )
        with self.assertRaisesRegex(SessionError, "epoch changed"):
            await self.service.prepare(dict(payload, memt_epoch="stale"))

    async def test_lost_publish_ack_recovers_published_slot(self):
        lease = await self.create(True)
        await self.control("begin", lease=lease, transaction="txn")
        candidate = self.runtime.worker_sessions.transactions["s"].slot
        original = self.call

        async def lose_publish_ack(rank, action, **payload):
            result = await original(rank, action, **payload)
            if action == "publish":
                raise TimeoutError
            return result

        self.call = lose_publish_ack
        with self.assertRaises(TimeoutError):
            await self.control("publish", lease=lease, transaction="txn")
        recovered = await self.control("recover", lease=lease)
        self.assertEqual(recovered["status"], "published")
        self.assertEqual(self.runtime.pool.sessions["s"], candidate)
        self.assertEqual(self.native.closes, 1)

    async def test_retained_kv_rejects_unpatched_sglang(self):
        with patch.object(self.streaming, "MEMT_LIFECYCLE_API_VERSION", 0):
            with self.assertRaisesRegex(SessionError, "lifecycle patch API v1"):
                await self.control("create", retain_kv=True)
        self.assertNotIn("s", self.runtime.pool.sessions)
        self.assertNotIn("s", self.native)

    async def test_native_abort_reason_is_preserved(self):
        lease = await self.create(False)
        reason = {"type": "abort", "message": "Out of memory during decode"}
        public_rid = MemoryRequest("s", "query", "public").rid

        async def native(scope, receive, send):
            body = json.loads((await receive())["body"])
            self.assertNotEqual(body["rid"], public_rid)
            result = {"meta_info": {"id": body["rid"], "finish_reason": reason}}
            await send({"type": "http.response.start", "status": 200})
            await send(
                {"type": "http.response.body", "body": json.dumps(result).encode()}
            )

        async def receive():
            payload = {
                "rid": public_rid,
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 1},
                "memt_lease": lease,
            }
            return {"type": "http.request", "body": json.dumps(payload).encode()}

        messages = []

        async def send(message):
            messages.append(message)

        middleware = MemoryRequestMiddleware(native, service=self.service)
        await middleware(
            {"type": "http", "method": "POST", "path": "/generate"}, receive, send
        )
        self.assertEqual(messages[0]["status"], 502)
        error = json.loads(messages[1]["body"])["error"]
        self.assertEqual(error["finish_reason"], reason)
        self.assertEqual(error["message"], reason["message"])
        self.assertFalse(self.runtime.worker_sessions.requests)
