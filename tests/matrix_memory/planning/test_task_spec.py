"""Validation branches for PageTaskOperation, TaskSpec and BatchSpec."""
import unittest
from unittest.mock import MagicMock

from memt_stack.matrix_memory.adapters.contract import OperatorDescriptor
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning.task import BatchSpec, PageTaskOperation, TaskSpec
from memt_stack.matrix_memory.planning.tile_scratch import TileScratch
from memt_stack.matrix_memory.execution.compute_scope import ScratchLifetime, ScratchSpec


# ---------------------------------------------------------------------------
# Minimal PageOutputDecomposition stand-in
# ---------------------------------------------------------------------------

class _Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


def _kernel(*_):
    pass


def _op(**kwargs):
    return PageTaskOperation(_Policy(), _kernel, **kwargs)


# ---------------------------------------------------------------------------
# Minimal adapter OperatorDescriptor helpers
# ---------------------------------------------------------------------------

def _descriptor_mock(name="op", kind="map", input_count=1):
    """Return a real OperatorDescriptor (frozen dataclass) with minimal data."""
    from memt_stack.matrix_memory.adapters.contract import DecompositionPolicy, NumericalPolicy, ResourceProfile
    decomp = MagicMock(spec=DecompositionPolicy)
    numerical = MagicMock(spec=NumericalPolicy)
    resource = MagicMock(spec=ResourceProfile)
    return OperatorDescriptor(
        name=name, kind=kind, input_count=input_count,
        factory=lambda: MagicMock(), decomposition=decomp,
        numerical=numerical, resource=resource,
    )


def _contract_mock(operators=None):
    """Return a minimal MemoryContract mock."""
    contract = MagicMock()
    contract.describe = MagicMock()
    contract.operators = MagicMock(return_value=operators or [])
    return contract


# ---------------------------------------------------------------------------
# PageTaskOperation validation
# ---------------------------------------------------------------------------

class PageTaskOperationTests(unittest.TestCase):
    def test_invalid_policy_raises(self):
        with self.assertRaisesRegex(TypeError, "PageOutputDecomposition"):
            PageTaskOperation(object(), _kernel)

    def test_non_callable_kernel_raises(self):
        with self.assertRaisesRegex(TypeError, "callable kernel"):
            PageTaskOperation(_Policy(), "not-callable")

    def test_invalid_scratch_type_raises(self):
        with self.assertRaisesRegex(TypeError, "TileScratch"):
            PageTaskOperation(_Policy(), _kernel, scratch="bad")

    def test_non_integer_ready_window_raises(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            PageTaskOperation(_Policy(), _kernel, ready_window=0)

    def test_bad_pipeline_depth_raises(self):
        with self.assertRaisesRegex(ValueError, "pipeline_depth"):
            PageTaskOperation(_Policy(), _kernel, pipeline_depth=3)

    def test_valid_construction(self):
        scratch = TileScratch(
            (ScratchSpec("q", "float32", (2,)),),
            (ScratchLifetime("q", 0, 0),),
        )
        op = PageTaskOperation(_Policy(), _kernel, ready_window=4,
                               scratch=scratch, pipeline_depth=2)
        self.assertEqual(op.ready_window, 4)
        self.assertEqual(op.pipeline_depth, 2)
        self.assertIs(op.scratch, scratch)


# ---------------------------------------------------------------------------
# TaskSpec validation
# ---------------------------------------------------------------------------

class TaskSpecTests(unittest.TestCase):
    def _source(self):
        return MagicMock()

    def test_empty_task_id_raises(self):
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            TaskSpec("", "map", (self._source(),), MagicMock())

    def test_bad_kind_raises(self):
        with self.assertRaisesRegex(ValueError, "kind must be"):
            TaskSpec("t", "bad-kind", (self._source(),), MagicMock())

    def test_after_as_string_raises(self):
        with self.assertRaisesRegex(TypeError, "sequence of task IDs"):
            TaskSpec("t", "map", (self._source(),), MagicMock(), after="dep")

    def test_after_with_empty_entry_raises(self):
        with self.assertRaisesRegex(ValueError, "non-empty task ID"):
            TaskSpec("t", "map", (self._source(),), MagicMock(), after=("",))

    def test_no_sources_raises(self):
        with self.assertRaisesRegex(ValueError, "at least one source"):
            TaskSpec("t", "map", (), MagicMock())

    def test_reduce_with_destination_raises(self):
        op = MagicMock()
        op.consume_tile = lambda *_: None
        with self.assertRaisesRegex(ValueError, "reduce requires one source"):
            TaskSpec("t", "reduce", (self._source(),), op,
                     destination=self._source())

    def test_reduce_with_multiple_sources_raises(self):
        op = MagicMock()
        op.consume_tile = lambda *_: None
        with self.assertRaisesRegex(ValueError, "reduce requires one source"):
            TaskSpec("t", "reduce", (self._source(), self._source()), op)

    def test_page_task_without_destination_raises(self):
        with self.assertRaisesRegex(ValueError, "page task requires"):
            TaskSpec("t", "page", (self._source(),), _op())

    def test_page_task_without_page_operation_raises(self):
        with self.assertRaisesRegex(ValueError, "page task requires"):
            TaskSpec("t", "page", (self._source(),),
                     MagicMock(), destination=self._source())

    def test_map_without_process_tile_raises(self):
        with self.assertRaisesRegex(TypeError, "StreamingOperation"):
            TaskSpec("t", "map", (self._source(),), object())

    def test_map_with_process_tile_with_dependencies_accepted(self):
        op = MagicMock()
        del op.process_tile
        op.process_tile_with_dependencies = MagicMock()
        task = TaskSpec("t", "map", (self._source(),), op)
        self.assertEqual(task.kind, "map")

    def test_reduce_without_consume_tile_raises(self):
        with self.assertRaisesRegex(TypeError, "reducer contract"):
            TaskSpec("t", "reduce", (self._source(),), object())

    def test_bad_read_mode_raises(self):
        op = MagicMock()
        op.process_tile = MagicMock()
        with self.assertRaisesRegex(ValueError, "unsupported read_mode"):
            TaskSpec("t", "map", (self._source(),), op,
                     read_mode="unknown-mode")

    def test_duplicate_after_raises(self):
        op = MagicMock()
        op.process_tile = MagicMock()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            TaskSpec("t", "map", (self._source(),), op,
                     after=("dep", "dep"))

    def test_self_dependency_raises(self):
        op = MagicMock()
        op.process_tile = MagicMock()
        with self.assertRaisesRegex(ValueError, "cannot depend on itself"):
            TaskSpec("t", "map", (self._source(),), op, after=("t",))

    def test_adapter_descriptor_without_contract_raises(self):
        desc = _descriptor_mock()
        with self.assertRaisesRegex(ValueError, "MemoryContract"):
            TaskSpec("t", "map", (self._source(),), desc)

    def test_adapter_kind_mismatch_raises(self):
        desc = _descriptor_mock(kind="reduce")
        contract = _contract_mock([desc])
        with self.assertRaisesRegex(ValueError, "kind must match"):
            TaskSpec("t", "map", (self._source(),), desc,
                     adapter_contract=contract)

    def test_adapter_input_count_mismatch_raises(self):
        desc = _descriptor_mock(kind="map", input_count=2)
        contract = _contract_mock([desc])
        with self.assertRaisesRegex(ValueError, "expects 2 input"):
            TaskSpec("t", "map", (self._source(),), desc,
                     adapter_contract=contract)

    def test_adapter_contract_without_descriptor_raises(self):
        op = MagicMock()
        op.process_tile = MagicMock()
        contract = _contract_mock()
        with self.assertRaisesRegex(ValueError, "adapter_contract requires"):
            TaskSpec("t", "map", (self._source(),), op,
                     adapter_contract=contract)

    def test_adapter_descriptor_not_in_contract_raises(self):
        desc = _descriptor_mock(name="op-a")
        contract = _contract_mock([])  # empty operators list
        # Bypass from_adapter; construct directly with mismatched contract.
        with self.assertRaisesRegex(ValueError, "not exposed by adapter_contract"):
            TaskSpec("t", "map", (self._source(),), desc,
                     adapter_contract=contract)

    def test_build_operation_adapter_path(self):
        desc = _descriptor_mock()
        contract = _contract_mock([desc])
        task = TaskSpec("t", "map", (self._source(),), desc,
                        adapter_contract=contract)
        built = task.build_operation()
        self.assertIsNotNone(built)

    def test_build_operation_non_adapter_path(self):
        op = MagicMock()
        op.process_tile = MagicMock()
        task = TaskSpec("t", "map", (self._source(),), op)
        self.assertIs(task.build_operation(), op)

    def test_operator_descriptor_property_non_adapter(self):
        op = MagicMock()
        op.process_tile = MagicMock()
        task = TaskSpec("t", "map", (self._source(),), op)
        self.assertIsNone(task.operator_descriptor)


# ---------------------------------------------------------------------------
# TaskSpec.from_adapter
# ---------------------------------------------------------------------------

class FromAdapterTests(unittest.TestCase):
    def _source(self):
        return MagicMock()

    def test_bad_contract_raises(self):
        with self.assertRaisesRegex(TypeError, "MemoryContract"):
            TaskSpec.from_adapter("t", object(), "op", (self._source(),))

    def test_unknown_operator_name_raises(self):
        contract = _contract_mock([_descriptor_mock(name="other")])
        with self.assertRaisesRegex(ValueError, "exactly one operator"):
            TaskSpec.from_adapter("t", contract, "op", (self._source(),))

    def test_duplicate_operator_name_raises(self):
        desc = _descriptor_mock()
        contract = _contract_mock([desc, desc])
        with self.assertRaisesRegex(ValueError, "exactly one operator"):
            TaskSpec.from_adapter("t", contract, "op", (self._source(),))

    def test_update_kind_requires_explicit_dynamic_binding(self):
        desc = _descriptor_mock(kind="update", input_count=1)
        contract = _contract_mock([desc])
        destination = self._source()
        with self.assertRaisesRegex(ValueError, "after_dependencies"):
            TaskSpec.from_adapter("u", contract, "op", (), destination=destination)
        task = TaskSpec.from_adapter(
            "u", contract, "op", (), destination=destination,
            read_mode="after_dependencies",
        )
        self.assertEqual(task.kind, "update")
        self.assertEqual(task.sources, ())
        self.assertIs(task.destination, destination)

    def test_update_input_count_includes_destination_base(self):
        desc = _descriptor_mock(kind="update", input_count=2)
        contract = _contract_mock([desc])
        with self.assertRaisesRegex(ValueError, "expects 2 input"):
            TaskSpec.from_adapter(
                "u", contract, "op", (), destination=self._source(),
                read_mode="after_dependencies",
            )

    def test_valid_from_adapter(self):
        desc = _descriptor_mock()
        contract = _contract_mock([desc])
        task = TaskSpec.from_adapter("t", contract, "op", (self._source(),))
        self.assertEqual(task.task_id, "t")
        self.assertEqual(task.kind, "map")
        self.assertIs(task.operation, desc)


# ---------------------------------------------------------------------------
# BatchSpec validation
# ---------------------------------------------------------------------------

class BatchSpecTests(unittest.TestCase):
    def _task(self, task_id, after=()):
        op = MagicMock()
        op.process_tile = MagicMock()
        return TaskSpec(task_id, "map", (MagicMock(),), op, after=after)

    def test_empty_tasks_raises(self):
        with self.assertRaisesRegex(ValueError, "at least one task"):
            BatchSpec(())

    def test_non_task_spec_raises(self):
        with self.assertRaisesRegex(TypeError, "TaskSpec"):
            BatchSpec(("not-a-task",))

    def test_duplicate_task_ids_raises(self):
        t = self._task("a")
        with self.assertRaisesRegex(ValueError, "unique"):
            BatchSpec((t, t))

    def test_unknown_dependency_raises(self):
        with self.assertRaisesRegex(ValueError, "unknown dependencies"):
            BatchSpec((self._task("a", after=("missing",)),))

    def test_by_id(self):
        a, b = self._task("a"), self._task("b")
        batch = BatchSpec((a, b))
        self.assertEqual(batch.by_id(), {"a": a, "b": b})
