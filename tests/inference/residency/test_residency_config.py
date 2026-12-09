"""Compatible opt-in configuration and explicit physical capacity limits."""

import json
import unittest
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch

from memt_stack.inference.runtime.config import RuntimeConfig
from memt_stack.inference.runtime.residency.config import (
    gpu_slot_capacity,
    materialized_state_capacity,
    validate_residency_server,
)
from memt_stack.inference.runtime.server.hooks import calculate_budget
from memt_stack.inference.validation import validate_runtime_config


class ResidencyConfigTests(unittest.TestCase):
    def test_runtime_overrides_are_canonical_json(self):
        for fields in (
            {},
            dict(
                tenant_budget_bytes=1000,
                tenants=(("a", 500, 100, None),),
                tenant_default_id="a",
            ),
        ):
            config = RuntimeConfig(**fields)
            runtime = validate_runtime_config({"memt_runtime": asdict(config)}, {}, {})
            self.assertEqual(runtime, json.loads(json.dumps(runtime)))

    def config(self):
        return RuntimeConfig(
            max_sessions_per_rank=4,
            max_inflight_commits_per_rank=2,
            gpu_state_slots=2,
            host_state_capacity=6,
            host_state_max_bytes=1 << 20,
        )

    def args(self):
        return SimpleNamespace(
            tp_size=1,
            ep_size=1,
            dp_size=1,
            pp_size=1,
            nnodes=1,
            disable_overlap_schedule=True,
            max_running_requests=1,
            cuda_graph_config={
                name: {"backend": "disabled"} for name in ("prefill", "decode")
            },
        )

    def test_old_checkpoint_fields_preserve_gpu_only_defaults(self):
        old = dict(
            max_sessions_per_rank=4, max_inflight_commits_per_rank=2, min_kv_tokens=1
        )
        config = RuntimeConfig.from_hf_config({"memt_runtime": old})
        self.assertEqual(gpu_slot_capacity(config), 6)
        self.assertEqual(config.host_state_capacity, 0)
        self.assertEqual(config.state_layout, "paged")
        with self.assertRaises(ValueError):
            RuntimeConfig.from_hf_config({"memt_runtime": {"min_kv_tokens": 1}})

    def test_paged_layout_override_and_memory_graph_gate(self):
        result = validate_runtime_config(
            {"memt_runtime": asdict(self.config())}, {}, {"state_layout": "paged"}
        )
        self.assertEqual(result["state_layout"], "paged")
        with self.assertRaisesRegex(ValueError, "state_layout"):
            replace(self.config(), state_layout="token_pages")
        for config in (self.config(), RuntimeConfig()):
            paged = replace(config, state_layout="paged")
            validate_residency_server(self.args(), paged)
            with patch.dict("os.environ", {"MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH": "1"}):
                args = self.args()
                args.cuda_graph_config["decode"]["backend"] = "breakable"
                validate_residency_server(args, paged)

    def test_materialized_report_handles_overprovisioned_and_serialized_pools(self):
        self.assertEqual(
            materialized_state_capacity(RuntimeConfig(gpu_state_slots=8)), 1
        )
        self.assertEqual(
            materialized_state_capacity(
                RuntimeConfig(
                    max_sessions_per_rank=100,
                    max_inflight_commits_per_rank=2,
                    gpu_state_slots=2,
                )
            ),
            1,
        )

    def test_invalid_opt_in_is_rejected(self):
        for fields in (
            dict(host_state_capacity=0),
            dict(host_state_capacity=2),
            dict(gpu_state_slots=None),
            dict(gpu_state_slots=True),
            dict(host_state_max_bytes=0),
            dict(host_state_reserve_bytes=-1),
            dict(host_state_capacity=True),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(self.config(), **fields)

    def test_cli_override_precedence_preserves_other_capacity_fields(self):
        fields = asdict(self.config())
        result = validate_runtime_config(
            {"memt_runtime": fields},
            {"memt_runtime": {"gpu_state_slots": 3}},
            {"gpu_state_slots": 2, "min_kv_tokens": None},
        )
        self.assertEqual(result["gpu_state_slots"], 2)
        self.assertEqual(result["host_state_capacity"], 6)
        self.assertEqual(result["host_state_reserve_bytes"], 1 << 30)

    def test_gpu_budget_uses_physical_slots_instead_of_logical_limit(self):
        config = self.config()
        budget = calculate_budget(
            free_gib=2,
            pre_model_load_gib=2,
            mem_fraction_static=0.9,
            session_bytes=1024,
            config=config,
        )
        self.assertEqual(budget.pool_bytes, 4096)
        self.assertEqual(gpu_slot_capacity(config), 2)

    def test_host_attention_tp_and_owned_decode_graph(self):
        args = self.args()
        args.tp_size = 2
        validate_residency_server(args, self.config())
        with patch.dict("os.environ", {"MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH": "1"}):
            args.cuda_graph_config["decode"]["backend"] = "breakable"
            validate_residency_server(args, self.config())
            args.cuda_graph_config["prefill"]["backend"] = "breakable"
            with self.assertRaises(ValueError):
                validate_residency_server(args, self.config())

    def test_unsupported_native_execution_and_oversized_batches_fail_startup(self):
        config = self.config()
        validate_residency_server(self.args(), config)
        for name, value in (
            ("ep_size", 2),
            ("dp_size", 2),
            ("pp_size", 2),
            ("max_running_requests", 2),
            ("disable_overlap_schedule", False),
        ):
            args = self.args()
            setattr(args, name, value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_residency_server(args, config)
        args = self.args()
        args.cuda_graph_config["decode"]["backend"] = "breakable"
        with self.assertRaises(ValueError):
            validate_residency_server(args, config)

    def test_gpu_only_slots_decouple_from_logical_sessions(self):
        config = replace(
            self.config(),
            max_sessions_per_rank=1000,
            host_state_capacity=0,
            host_state_max_bytes=0,
            gpu_state_slots=3,
        )
        self.assertEqual(gpu_slot_capacity(config), 3)
        self.assertEqual(materialized_state_capacity(config), 1)
        with self.assertRaisesRegex(ValueError, "at least two"):
            replace(config, gpu_state_slots=1)

    def test_host_capacity_covers_materialized_not_logical_sessions(self):
        config = replace(
            self.config(), max_sessions_per_rank=1000, host_state_capacity=8
        )
        self.assertEqual(materialized_state_capacity(config), 6)
        self.assertEqual(gpu_slot_capacity(config), 2)

    def test_first_commit_requires_two_slots_and_batches_reserve_destinations(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            validate_residency_server(
                self.args(), replace(self.config(), gpu_state_slots=1)
            )
        for slots, commits, allowed in ((2, 2, 1), (3, 1, 2), (4, 2, 2), (5, 1, 4)):
            cfg = replace(
                self.config(),
                gpu_state_slots=slots,
                max_inflight_commits_per_rank=commits,
            )
            args = self.args()
            args.max_running_requests = allowed
            validate_residency_server(args, cfg)
            args.max_running_requests += 1
            with self.assertRaisesRegex(ValueError, "max_running_requests"):
                validate_residency_server(args, cfg)
