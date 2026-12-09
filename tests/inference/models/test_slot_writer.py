"""Compare both slot writer implementations to their dense packed entry points."""

import torch

from tests.inference.fixtures.state_host_fixtures import PinnedHardwareTestCase


class SlotWriterTests(PinnedHardwareTestCase):
    def test_flash_block_reads_scattered_pages_and_masked_rows(self):
        from memt_stack.inference.models.deepseek.config import DeepSeekMemoryConfig
        from memt_stack.inference.models.deepseek.layer import DeepSeekMemoryBlock
        from memt_stack.inference.runtime.state.paged import PagedStatePool

        torch.manual_seed(103)
        config = DeepSeekMemoryConfig(
            hidden_size=64,
            num_heads=2,
            head_dim=32,
            q_rank=32,
            kv_rank=16,
            kv_groups=1,
            gate_rank=16,
            norm_eps=1e-6,
            output_softcap=20.0,
            chunk_tokens=64,
            layers=(0,),
        )
        block = DeepSeekMemoryBlock(config, device="cuda")
        with torch.no_grad():
            block.k_group_up.normal_(std=0.1)
            block.v_group_up.normal_(std=0.1)
        pool = PagedStatePool(
            config.state_shapes,
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cuda",
            page_slab_bytes=4096,
        )
        leases = [pool.take_slot() for _ in range(3)]
        try:
            for lease in leases:
                pool.write_layer(
                    lease.slot_id, 0, torch.randn(1, 2, 32, 32, device="cuda") * 0.1
                )
            dense = torch.cat(
                (
                    pool.read_layer(2, 0),
                    torch.zeros(1, 2, 32, 32, device="cuda"),
                    pool.read_layer(0, 0),
                )
            )
            hidden = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
            expected, _ = block.packed(
                hidden, dense, lengths=(1, 1, 1), commit=False, write_states=dense
            )
            observed, final = block.packed_query_pages(
                hidden, pool.page_table(0, (2, -1, 0)), lengths=(1, 1, 1)
            )
            self.assertIsNone(final)
            self.assertTrue(torch.isfinite(observed).all())
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        finally:
            for lease in leases:
                pool.return_slot(lease)

    def test_permuted_candidates_keep_prior_read_and_untouched_neighbors(self):
        from memt_stack.inference.models.deepseek.ops.packed import token_memory_packed as flash
        from memt_stack.inference.models.qwen.ops.packed import token_memory_packed as qwen

        lengths = (65, 4)
        shape = (1, sum(lengths), 2, 32)
        rng = torch.Generator(device="cuda").manual_seed(47)

        def sample(shape, dtype):
            return torch.randn(shape, dtype=dtype, device="cuda", generator=rng) * 0.1

        q, k, v, write = [sample(shape, torch.bfloat16) for _ in range(4)]
        decay = -sample(shape, torch.float32).abs()
        slots = torch.tensor([3, 1], device="cuda")
        for writer in (qwen, flash):
            with self.subTest(writer=writer.__module__):
                pool = sample((5, 2, 32, 32), torch.float32)
                expected_pool = pool.clone()
                dense = pool.index_select(0, slots)
                options = dict(lengths=lengths, scale=32**-0.5, chunk_tokens=64)
                if writer is qwen:
                    options["erase"] = torch.ones_like(k)
                expected_read, final = writer(
                    q, k, v, decay, write, dense, dense, **options
                )
                expected_pool.index_copy_(0, slots, final)
                read, final = writer(
                    q,
                    k,
                    v,
                    decay,
                    write,
                    pool,
                    pool,
                    read_slots=slots,
                    **options,
                )
                self.assertIsNone(final)
                torch.testing.assert_close(read, expected_read, atol=0, rtol=0)
                torch.testing.assert_close(pool, expected_pool, atol=0, rtol=0)

    def test_separate_destination_slots_leave_sources_untouched(self):
        """A commit writes its candidate while the published source stays intact."""
        from memt_stack.inference.models.deepseek.ops.packed import token_memory_packed as flash
        from memt_stack.inference.models.qwen.ops.packed import token_memory_packed as qwen

        lengths = (65, 4)
        shape = (1, sum(lengths), 2, 32)
        rng = torch.Generator(device="cuda").manual_seed(53)

        def sample(shape, dtype):
            return torch.randn(shape, dtype=dtype, device="cuda", generator=rng) * 0.1

        q, k, v, write = [sample(shape, torch.bfloat16) for _ in range(4)]
        decay = -sample(shape, torch.float32).abs()
        sources = torch.tensor([3, 1], device="cuda")
        destinations = torch.tensor([4, 2], device="cuda")
        for writer in (qwen, flash):
            with self.subTest(writer=writer.__module__):
                pool = sample((5, 2, 32, 32), torch.float32)
                expected_pool = pool.clone()
                dense = pool.index_select(0, sources)
                options = dict(lengths=lengths, scale=32**-0.5, chunk_tokens=64)
                if writer is qwen:
                    options["erase"] = torch.ones_like(k)
                expected_read, final = writer(
                    q, k, v, decay, write, dense, dense, **options
                )
                expected_pool.index_copy_(0, destinations, final)
                read, stored = writer(
                    q,
                    k,
                    v,
                    decay,
                    write,
                    pool,
                    pool,
                    read_slots=sources,
                    write_slots=destinations,
                    **options,
                )
                self.assertIsNone(stored)
                torch.testing.assert_close(read, expected_read, atol=0, rtol=0)
                torch.testing.assert_close(pool, expected_pool, atol=0, rtol=0)

    def test_runtime_accumulates_three_cuda_commits_against_dense_oracle(self):
        from memt_stack.inference.models.qwen.config import QwenMemoryConfig
        from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
        from memt_stack.inference.runtime.execution.executor import MemoryRuntime
        from memt_stack.inference.runtime.state.paged import PagedStatePool
        from tests.inference.fixtures.state_fixtures import batch

        for layout in ("contiguous", "paged"):
            with self.subTest(layout=layout):
                config = QwenMemoryConfig(
                    hidden_size=64,
                    num_heads=2,
                    head_dim=32,
                    layers=(0, 1),
                    rms_norm_eps=1e-6,
                    chunk_tokens=64,
                    output_gate_softcap=20.0,
                )
                torch.manual_seed(917)
                blocks = {
                    layer: QwenMemoryBlock(config, device="cuda")
                    for layer in config.layers
                }
                pool = PagedStatePool(
                    {layer: (1, 2, 32, 32) for layer in blocks},
                    max_sessions_per_rank=1,
                    max_inflight_commits_per_rank=1,
                    device="cuda",
                    backend_layout=layout, page_slab_bytes=4096,
                )
                runtime = MemoryRuntime(pool)
                self.addCleanup(runtime.close)
                sessions = runtime.worker_sessions
                sessions.create("a")
                sessions.states.materialize(sessions.sessions["a"])
                source = sessions.states.resolve(
                    sessions.sessions["a"]
                ).physical.slot_id
                for layer, shape in pool.geometry.layer_shapes.items():
                    pool.write_layer(
                        source, layer, torch.randn(shape, device="cuda") * 0.1
                    )
                published = {
                    layer: pool.read_layer(source, layer).clone()
                    for layer in pool.storage
                }
                oracle = {layer: value.clone() for layer, value in published.items()}
                sessions.begin("a", "t")
                for step in range(3):
                    rid = f"memt|a|commit:65|cuda{step}"
                    sessions.prepare(rid, "t")
                    runtime.begin(batch([rid], [65]))
                    hidden = torch.randn(65, 64, dtype=torch.bfloat16, device="cuda")
                    for layer, block in blocks.items():
                        expected_read, oracle[layer] = block.packed(
                            hidden,
                            oracle[layer],
                            lengths=(65,),
                            commit=True,
                            write_states=oracle[layer],
                        )
                        output = torch.empty_like(hidden)
                        runtime.run_layer(layer, hidden, output, block)
                        torch.testing.assert_close(
                            output, expected_read, rtol=0, atol=0
                        )
                    runtime.finish(True)
                    candidate = sessions.states.resolve(
                        sessions.transactions["a"].candidate
                    )
                    for layer, storage in pool.storage.items():
                        torch.testing.assert_close(
                            pool.read_layer(candidate.physical.slot_id, layer),
                            oracle[layer],
                            rtol=0,
                            atol=0,
                        )
                        torch.testing.assert_close(
                            pool.read_layer(source, layer),
                            published[layer],
                            rtol=0,
                            atol=0,
                        )
                    sessions.fence("a")
                sessions.publish("a", "t")

                # A missing layer must close every generic writer without
                # publishing or invalidating the now-published source pages.
                from memt_stack.inference.protocol import SessionError

                sessions.begin("a", "rollback")
                rid = "memt|a|commit:65|rollback"
                sessions.prepare(rid, "rollback")
                runtime.begin(batch([rid], [65]))
                runtime.run_layer(0, hidden, torch.empty_like(hidden), blocks[0])
                with self.assertRaisesRegex(SessionError, "Not all"):
                    runtime.finish(True)
                failed = sessions.transactions["a"].candidate
                self.assertTrue(sessions.states.inspect(failed).poisoned)
                published_state = sessions.states.resolve(sessions.sessions["a"])
                for layer in pool.storage:
                    torch.testing.assert_close(
                        pool.read_layer(published_state.physical.slot_id, layer),
                        oracle[layer],
                        rtol=0,
                        atol=0,
                    )
                sessions.abort("a", "rollback")
                # Failed forwards retain pins until their CUDA event completes.
                torch.cuda.current_stream().synchronize()
                runtime.residency.poll()
                self.assertEqual(pool.free_slots, pool.capacity - 1)
                if pool.matrix_delegate is not None:
                    self.assertEqual(
                        pool.matrix_delegate.pages.metrics()["pages_live"],
                        sum(shape[1] for shape in pool.geometry.layer_shapes.values()),
                    )

    def test_qwen_and_flash_write_noncontiguous_pages(self):
        from memt_stack.inference.models.deepseek.ops.packed import token_memory_packed as flash
        from memt_stack.inference.models.qwen.ops.packed import token_memory_packed as qwen
        from memt_stack.inference.runtime.state.paged import PagedStatePool

        torch.manual_seed(71)
        lengths = (65, 4)
        shape = (1, sum(lengths), 2, 32)
        q, k = [
            torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.1
            for _ in range(2)
        ]
        v, write = [
            torch.randn((*shape[:-1], 64), device="cuda", dtype=torch.bfloat16) * 0.1
            for _ in range(2)
        ]
        decay = -torch.randn(shape, device="cuda").abs() * 0.1
        initial = torch.randn(5, 2, 32, 64, device="cuda") * 0.1
        for writer in (qwen, flash):
            with self.subTest(writer=writer.__module__):
                # Flash's released WY transform uses a square head. Qwen also
                # exercises rectangular pages with independent K/V dimensions.
                value_dim = 64 if writer is qwen else 32
                values = v[..., :value_dim].contiguous()
                gates = write[..., :value_dim].contiguous()
                initial_state = initial[..., :value_dim].contiguous()
                pool = PagedStatePool(
                    {0: (1, 2, 32, value_dim)},
                    max_sessions_per_rank=4,
                    max_inflight_commits_per_rank=1,
                    device="cuda",
                    page_slab_bytes=32 * value_dim * 4,
                )
                leases = [pool.take_slot() for _ in range(5)]
                for lease, data in zip(leases, initial_state, strict=True):
                    pool.write_layer(lease.slot_id, 0, data.unsqueeze(0))
                source_ids, target_ids = (3, 1), (4, 2)
                sources, targets = (
                    pool.page_table(0, source_ids),
                    pool.page_table(0, target_ids),
                )
                dense = initial_state[list(source_ids)]
                options = dict(lengths=lengths, scale=32**-0.5, chunk_tokens=64)
                if writer is qwen:
                    options["erase"] = torch.ones_like(k)
                expected_read, final = writer(
                    q, k, values, decay, gates, dense, dense, **options
                )
                expected = initial_state.clone()
                expected[list(target_ids)] = final
                read, result = writer(
                    q,
                    k,
                    values,
                    decay,
                    gates,
                    sources,
                    sources,
                    read_slots=sources,
                    write_slots=targets,
                    paged=True,
                    **options,
                )
                self.assertIsNone(result)
                torch.testing.assert_close(read, expected_read, rtol=0, atol=0)
                # Subsequent Candidate updates may use the source pages as the
                # implicit destination, without a separate destination table.
                expected_read, next_final = writer(
                    q, k, values, decay, gates, final, final, **options
                )
                read, result = writer(
                    q,
                    k,
                    values,
                    decay,
                    gates,
                    targets,
                    targets,
                    read_slots=targets,
                    paged=True,
                    **options,
                )
                self.assertIsNone(result)
                torch.testing.assert_close(read, expected_read, rtol=0, atol=0)
                expected[list(target_ids)] = next_final
                for index, lease in enumerate(leases):
                    torch.testing.assert_close(
                        pool.read_layer(lease.slot_id, 0)[0],
                        expected[index],
                        rtol=0,
                        atol=0,
                    )
                    pool.return_slot(lease)
