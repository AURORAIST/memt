import unittest
from dataclasses import replace
from operator import add, sub
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from memt_sglang.models.qwen.integration import QwenMemoryHooks
from memt_sglang.protocol import MemoryRequest, ReceiptStatus, SessionError
from memt_sglang.runtime.executor import MemoryRuntime
from memt_sglang.runtime.method import (
    MemoryMethod,
    MemoryRead,
    configured_memory_methods,
    default_memory_method,
    memory_method_factory,
    register_memory_method,
)
from memt_sglang.runtime.state import StatePool

SHAPE = (1, 1)


def batch(*rids, lengths, prefixes=None):
    return SimpleNamespace(
        rids=rids,
        forward_mode=SimpleNamespace(
            is_idle=lambda: False, is_decode=lambda: False, is_extend=lambda: True
        ),
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=prefixes or [0] * len(rids),
    )


def runtime():
    pool = StatePool(
        {0: SHAPE},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    return MemoryRuntime(pool)


def read(hidden, state, *, lengths, commit, write_states):
    assert not commit
    return hidden + state.repeat_interleave(torch.tensor(lengths), dim=0), None


def update(hidden, state, *, lengths, commit, write_states):
    assert commit
    return hidden * 2, write_states + 7


class MemoryMethodTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict("os.environ", {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.runtime = runtime()
        self.sessions = self.runtime.worker_sessions
        self.method = MemoryMethod(SHAPE, read, update, add)
        self.sessions.create("read")
        self.sessions.create("write")
        self.sessions.begin("write", "txn")
        self.query = MemoryRequest("read", "query", "q").rid
        self.commit = MemoryRequest("write", "commit", "c", length=2).rid

    def test_packed_dispatch_and_single_receipt(self):
        self.sessions.prepare(self.query)
        self.sessions.prepare(self.commit, "txn")
        published = self.runtime.pool.sessions
        storage = self.runtime.pool.storage[0]
        storage[published["read"]].fill_(3)
        candidate = self.sessions.transactions["write"].slot
        step = batch(self.query, "ordinary", self.commit, lengths=[1, 1, 2])
        self.runtime.begin(step)
        hidden = torch.tensor([[1.0], [10.0], [2.0], [3.0]])
        output = self.runtime.run_layer(
            0, hidden, torch.empty_like(hidden), self.method
        )
        torch.testing.assert_close(output, torch.tensor([[4.0], [0.0], [4.0], [6.0]]))
        self.runtime.finish(True)
        self.assertEqual(
            self.sessions.status("write")["receipts"]["c"], ReceiptStatus.APPLIED
        )
        self.assertEqual(storage[published["write"]].item(), 0)
        self.assertEqual(storage[candidate].item(), 7)
        with self.assertRaises(RuntimeError):
            self.sessions.advance(self.commit, 2)
        retired = self.runtime.begin(batch(self.commit, lengths=[2]))
        self.assertFalse(retired.samples)
        self.runtime.finish(True)
        with self.assertRaisesRegex(SessionError, "Fence"):
            self.sessions.publish("write", "txn")
        self.sessions.fence("write", self.commit)
        self.sessions.publish("write", "txn")
        self.assertEqual(published["write"], candidate)
        self.assertEqual(storage[published["read"]].item(), 3)

    def test_incomplete_commit_never_publishes(self):
        self.sessions.prepare(self.commit, "txn")
        for invalid in (
            batch(self.commit, lengths=[1]),
            batch(self.commit, lengths=[2], prefixes=[1]),
        ):
            with self.assertRaisesRegex(ValueError, "split or has a cached prefix"):
                self.runtime.begin(invalid)
        self.runtime.begin(batch(self.commit, lengths=[2]))
        hidden = torch.ones(2, 1)
        self.runtime.run_layer(0, hidden, torch.empty_like(hidden), self.method)
        self.runtime.finish(False)
        self.sessions.fence("write", self.commit)
        self.assertEqual(
            self.sessions.status("write")["receipts"]["c"], ReceiptStatus.ABORTED
        )
        with self.assertRaisesRegex(SessionError, "aborted"):
            self.sessions.publish("write", "txn")
        self.sessions.abort("write", "txn")
        self.assertEqual(self.runtime.pool.free_slots, 1)
        retired = self.runtime.begin(batch(self.commit, lengths=[2]))
        self.assertFalse(retired.samples)
        self.runtime.finish(True)

    def test_adapter_selects_read_and_fusion_before_forward(self):
        class Block(nn.Linear):
            num_heads = head_dim = value_dim = 1
            packed = staticmethod(update)
            packed_query_slots = staticmethod(lambda *args, **kwargs: None)

        class Layer(nn.Module):
            attn_tp_size = num_heads = head_dim = 1
            attn_tp_rank = 0

            def __init__(self):
                super().__init__()
                self.qkv_proj = nn.Identity()
                self.o_proj = nn.Linear(1, 1, bias=False)

        block = Block(1, 1)
        layer = Layer()
        with torch.no_grad():
            layer.o_proj.weight.fill_(1)
        model = SimpleNamespace(
            memt_runtime=self.runtime,
            memt_state_shapes={0: SHAPE},
            model=SimpleNamespace(layers=[layer]),
        )
        default = default_memory_method(block, SHAPE)
        self.assertEqual(default.update, block.packed)
        self.assertEqual(default.packed_query_slots, block.packed_query_slots)
        with self.assertRaisesRegex(ValueError, "incompatible packed state"):
            QwenMemoryHooks(
                model, {0: block}, methods={0: replace(self.method, state_shape=(1, 2))}
            )
        hooks = QwenMemoryHooks(
            model, {0: block}, methods={0: replace(self.method, fuse=sub)}
        )
        self.sessions.prepare(self.query)
        hidden = torch.ones(1, 1)

        def native(*args):
            return layer.o_proj(layer.qkv_proj(hidden))

        result = hooks.forward(native, None, None, batch(self.query, lengths=[1]))
        torch.testing.assert_close(result, torch.zeros_like(hidden))
        self.assertIsNone(self.runtime.plan)
        with self.assertRaisesRegex(RuntimeError, "residual was not consumed"):
            hooks.forward(
                lambda *args: layer.qkv_proj(hidden),
                None,
                None,
                batch(self.query, lengths=[1]),
            )
        self.assertIsNone(self.runtime.plan)
        self.assertFalse(hooks.pending)


class ConfiguredMemoryMethodTests(unittest.TestCase):
    def test_configured_read_preserves_semantics_with_slot_read(self):
        calls = []

        class Block:
            def packed(self, *args, **kwargs):
                raise AssertionError("Default reader ran for a custom method")

            def packed_query_slots(self, *args, **kwargs):
                raise AssertionError("Default slot reader ran for a custom method")

        def custom_packed(hidden, state, *, lengths, commit, write_states):
            calls.append("packed")
            return hidden + 13, None

        def custom_slots(hidden, state_pool, slots, *, lengths):
            calls.append("slots")
            return hidden + 13, None

        config = {
            "memt_runtime": {
                "max_sessions_per_rank": 2,
                "max_inflight_commits_per_rank": 1,
                "min_kv_tokens": 1,
                "memory_method": "test-reader",
            }
        }
        for slot_read, has_own_slots, expected in (
            (False, True, "packed"),
            (True, True, "slots"),
            (True, False, "packed"),
        ):
            with (
                self.subTest(slot_read=slot_read, has_own_slots=has_own_slots),
                patch.dict("memt_sglang.runtime.method._methods", clear=True),
                patch.dict(
                    "os.environ",
                    {
                        "MEMT_EXPERIMENT_SLOT_READ": str(int(slot_read)),
                        "MEMT_EXPERIMENT_PADDED_DECODE_QUERY": str(int(slot_read)),
                    },
                    clear=True,
                ),
            ):
                reader = (
                    MemoryRead(custom_packed, custom_slots)
                    if has_own_slots
                    else custom_packed
                )
                register_memory_method(
                    "test-reader", lambda layer, default: replace(default, read=reader)
                )
                methods = configured_memory_methods(config, {0: Block()}, {0: SHAPE})
                assert methods is not None
                engine = runtime()
                engine.worker_sessions.create("s")
                rid = MemoryRequest("s", "query", "r").rid
                engine.worker_sessions.prepare(rid)
                step = batch(rid, lengths=[1])
                step.forward_mode.is_decode = lambda: True
                engine.begin(step)
                hidden = torch.ones(1, 1)
                out = engine.run_layer(0, hidden, torch.empty_like(hidden), methods[0])
                engine.finish(True)
                torch.testing.assert_close(out, torch.full_like(hidden, 14))
                self.assertEqual(calls.pop(), expected)

    def test_legacy_runtime_config_selects_default_method(self):
        config = {
            "memt_runtime": {
                "max_sessions_per_rank": 1,
                "max_inflight_commits_per_rank": 1,
                "min_kv_tokens": 1,
            }
        }
        self.assertIsNone(configured_memory_methods(config, {}, {}))

    def test_installed_method_is_loaded_by_name(self):
        def factory(layer, default):
            return default

        entry_point = SimpleNamespace(load=lambda: factory)
        with patch(
            "memt_sglang.runtime.method.entry_points", return_value=[entry_point]
        ) as discover:
            self.assertIs(memory_method_factory("installed-v1"), factory)
        discover.assert_called_once_with(
            group="memt_sglang.memory_methods", name="installed-v1"
        )
