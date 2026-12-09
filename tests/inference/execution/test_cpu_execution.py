"""CPU execution backend: a real memory block runs through the full step lifecycle."""

import math
import unittest

import torch

from memt_stack.inference.models.qwen.config import QwenMemoryConfig
from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
from memt_stack.inference.models.qwen.ops.reference import reference_l2norm
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.paged import PagedStatePool
from tests.inference.fixtures.state_fixtures import batch
from tests.inference.fixtures.state_host_fixtures import PinnedHardwareTestCase

HEADS, DIM, HIDDEN, CHUNK = 2, 4, 8, 4


def memory_config():
    return QwenMemoryConfig(
        hidden_size=HIDDEN,
        num_heads=HEADS,
        head_dim=DIM,
        layers=(0,),
        rms_norm_eps=1e-6,
        chunk_tokens=CHUNK,
        output_gate_softcap=20.0,
    )


def make_block(seed=11):
    torch.manual_seed(seed)
    # FP32 parameters keep the comparison against the FP64 reference meaningful.
    return QwenMemoryBlock(memory_config(), device="cpu").float().eval()


def project(memory, hidden):
    """Independent projection of one packed batch; the oracle's own statement."""
    batch_hidden = hidden.unsqueeze(0)
    weight = memory.in_proj.weight
    q, k, v = torch.nn.functional.linear(
        batch_hidden, weight[: memory.qkv_width]
    ).split(memory.qkv_rows, dim=-1)
    q, k, v = [
        item.view(1, len(hidden), memory.num_heads, memory.head_dim)
        for item in (q, k, v)
    ]
    gate = memory.g_down(
        torch.nn.functional.linear(batch_hidden, weight[-memory.gate_rank :])
    )
    erase, write, log_decay = memory._write_gates(
        torch.nn.functional.linear(batch_hidden, weight[memory._write_gate_slice]),
        1,
        len(hidden),
    )
    return (
        q.squeeze(0),
        k.squeeze(0),
        v.squeeze(0),
        gate.squeeze(0),
        erase.squeeze(0),
        write.squeeze(0),
        log_decay.squeeze(0),
    )


def expected_read(memory, hidden, state):
    """read[t] = scale * l2norm(q_t) @ S_sample_start."""
    query = project(memory, hidden)[0]
    return (
        torch.einsum("thk,hkv->thv", reference_l2norm(query), state) * memory.read_scale
    )


def expected_output(memory, read, hidden):
    gate = project(memory, hidden)[3]
    dim = memory.head_dim
    output = memory.o_norm(read.reshape(-1, dim), gate.reshape(-1, dim))
    return output.view(len(hidden), memory.value_dim)


def sequential_state(memory, hidden, state):
    """Token-by-token GDN-2 recurrence; independent of the chunked WY algebra."""
    _, k, v, _, erase, write, log_decay = project(memory, hidden)
    key = (reference_l2norm(k).double() * erase.double()).permute(1, 0, 2)
    value = v.double().permute(1, 0, 2) * write.double().permute(1, 0, 2)
    decay = torch.exp2(log_decay.double().permute(1, 0, 2) / math.log(2.0))
    current = state.double()
    for index in range(len(hidden)):
        previous = current * decay[:, index][:, :, None]
        residual = value[:, index] - torch.bmm(
            key[:, index][:, None, :], previous
        ).squeeze(1)
        current = previous + key[:, index][:, :, None] * residual[:, None, :]
    return current


class CpuExecutionTests(unittest.TestCase):
    def setUp(self):
        self.memory = make_block()
        self.pool = PagedStatePool(
            {0: (1, HEADS, DIM, DIM)},
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cpu",
        )
        self.runtime = MemoryRuntime(self.pool)
        self.sessions = self.runtime.worker_sessions
        self.sessions.create("a")
        torch.manual_seed(5)
        self.published = torch.randn(1, HEADS, DIM, DIM)
        self.pool.write_layer(self.slot("a"), 0, self.published)

    def slot(self, session):
        handle = self.sessions.sessions[session]
        self.sessions.states.materialize(handle)
        lease = self.sessions.states.resolve(handle).physical
        return lease.slot_id

    def state(self, session="a"):
        return self.pool.read_layer(self.slot(session), 0)[0]

    def query(self, hidden, rid="memt|a|query|q1"):
        self.sessions.prepare(rid)
        self.runtime.begin(batch([rid], [len(hidden)]))
        output = torch.empty(len(hidden), self.memory.value_dim)
        self.runtime.run_layer(0, hidden, output, self.memory)
        self.runtime.finish(True)
        return output

    def commit(self, hidden, nonce="r1"):
        self.sessions.begin("a", "t")
        rid = f"memt|a|commit:{len(hidden)}|{nonce}"
        self.sessions.prepare(rid, "t")
        self.runtime.begin(batch([rid], [len(hidden)]))
        output = torch.empty(len(hidden), self.memory.value_dim)
        self.runtime.run_layer(0, hidden, output, self.memory)
        self.runtime.finish(True)
        self.sessions.fence("a")
        self.sessions.publish("a", "t")
        return output

    def test_query_matches_snapshot_read_on_cpu(self):
        hidden = torch.randn(3, HIDDEN)
        read = expected_read(self.memory, hidden, self.published[0])
        torch.testing.assert_close(
            self.query(hidden), expected_output(self.memory, read, hidden)
        )

    def test_query_zero_state_reads_nothing(self):
        self.pool.write_layer(self.slot("a"), 0, None)
        output = self.query(torch.randn(2, HIDDEN))
        self.assertTrue(torch.all(output == 0))

    def test_commit_reads_published_and_matches_token_recurrence(self):
        hidden = torch.randn(6, HIDDEN)
        read = expected_read(self.memory, hidden, self.published[0])
        output = self.commit(hidden)
        # The commit residual comes from the published snapshot, not the new state.
        torch.testing.assert_close(output, expected_output(self.memory, read, hidden))
        expected = sequential_state(self.memory, hidden, self.published[0])
        torch.testing.assert_close(
            self.state().double(), expected, rtol=1e-5, atol=1e-6
        )
        self.assertEqual(
            self.sessions.states.resolve(self.sessions.sessions["a"]).content_version, 1
        )

    def test_two_commits_accumulate_and_stay_readable(self):
        first, second = torch.randn(5, HIDDEN), torch.randn(4, HIDDEN)
        self.commit(first)
        after_first = self.state().clone()
        self.commit(second, nonce="r2")
        expected = sequential_state(
            self.memory,
            second,
            sequential_state(self.memory, first, self.published[0]).float(),
        )
        torch.testing.assert_close(
            self.state().double(), expected, rtol=1e-5, atol=1e-6
        )
        self.assertFalse(torch.equal(self.state(), after_first))
        hidden = torch.randn(2, HIDDEN)
        read = expected_read(self.memory, hidden, self.state())
        torch.testing.assert_close(
            self.query(hidden, "memt|a|query|q2"),
            expected_output(self.memory, read, hidden),
        )

    def test_matrix_query_masks_padded_rows(self):
        self.runtime.padded_decode_query = self.runtime.slot_read = True
        self.sessions.create("b")
        self.pool.write_layer(self.slot("b"), 0, self.published)
        rids = ["memt|a|query|mask0", "retired", "memt|b|query|mask2"]
        for rid in (rids[0], rids[2]):
            self.sessions.prepare(rid)
        self.runtime.begin(batch(rids, decode=True))
        hidden = torch.randn(3, HIDDEN)
        output = torch.empty_like(hidden)
        self.runtime.run_layer(0, hidden, output, self.memory)
        self.runtime.finish(True)
        self.assertTrue(torch.all(output[1] == 0))
        expected = expected_read(self.memory, hidden[:1], self.published[0])
        torch.testing.assert_close(
            output[0], expected_output(self.memory, expected, hidden[:1])[0]
        )

    def test_reference_rejects_mismatched_state_geometry(self):
        with self.assertRaises(ValueError):
            self.memory.packed(
                torch.zeros(2, HIDDEN),
                torch.zeros(1, HEADS, DIM, DIM + 1),
                lengths=[1, 1],
                commit=False,
                write_states=None,
            )

    def test_matrix_commit_preserves_the_source_snapshot(self):
        source = self.state().clone()
        hidden = torch.randn(6, HIDDEN)
        output = self.commit(hidden)
        expected = sequential_state(self.memory, hidden, source)
        torch.testing.assert_close(
            self.state().double(), expected, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            output,
            expected_output(
                self.memory, expected_read(self.memory, hidden, source), hidden
            ),
        )


class CrossBackendTests(PinnedHardwareTestCase):
    """The reference and the released kernels must answer the same commit."""

    def test_reference_matches_triton_commit(self):
        big = QwenMemoryConfig(
            hidden_size=64,
            num_heads=2,
            head_dim=64,
            layers=(0,),
            rms_norm_eps=1e-6,
            chunk_tokens=64,
            output_gate_softcap=20.0,
        )
        torch.manual_seed(29)
        gpu = QwenMemoryBlock(big, device="cuda")
        cpu = QwenMemoryBlock(big, device="cpu").float()
        cpu.load_state_dict(
            {name: value.float() for name, value in gpu.state_dict().items()}
        )
        length = 96
        hidden = torch.randn(length, big.hidden_size, dtype=torch.bfloat16).cuda()
        states = torch.randn(1, big.num_heads, big.head_dim, big.head_dim) * 0.1
        gpu_read, gpu_final = gpu.packed(
            hidden,
            states.cuda(),
            lengths=[length],
            commit=True,
            write_states=states.cuda(),
        )
        cpu_states = states.clone()
        cpu_read, cpu_final = cpu._reference_packed(
            hidden.float().cpu(), cpu_states, lengths=[length], commit=True
        )
        torch.testing.assert_close(gpu_final.cpu(), cpu_final, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(
            gpu_read.float().cpu(), cpu_read, rtol=2e-2, atol=2e-2
        )

    def test_reference_matches_triton_query(self):
        big = QwenMemoryConfig(
            hidden_size=64,
            num_heads=2,
            head_dim=64,
            layers=(0,),
            rms_norm_eps=1e-6,
            chunk_tokens=64,
            output_gate_softcap=20.0,
        )
        torch.manual_seed(31)
        gpu = QwenMemoryBlock(big, device="cuda")
        cpu = QwenMemoryBlock(big, device="cpu").float()
        cpu.load_state_dict(
            {name: value.float() for name, value in gpu.state_dict().items()}
        )
        hidden = torch.randn(7, big.hidden_size, dtype=torch.bfloat16).cuda()
        states = torch.randn(1, big.num_heads, big.head_dim, big.head_dim) * 0.1
        gpu_read, final = gpu.packed(
            hidden, states.cuda(), lengths=[7], commit=False, write_states=states.cuda()
        )
        self.assertIsNone(final)
        cpu_read, _ = cpu._reference_packed(
            hidden.float().cpu(), states, lengths=[7], commit=False
        )
        torch.testing.assert_close(
            gpu_read.float().cpu(), cpu_read, rtol=2e-2, atol=2e-2
        )


if __name__ == "__main__":
    unittest.main()
