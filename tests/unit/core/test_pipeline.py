"""Tests for ryze.core.pipeline module."""

from unittest.mock import MagicMock

import pytest

from ryze.core.pipeline import PipelineOrchestrator
from ryze.core.task import ResourceRequirement, RyzeTask, TaskResult, TaskStatus, TaskType
from ryze.exceptions import PipelineError


class DummyTask(RyzeTask):
    def __init__(self, name="dummy", should_fail=False):
        super().__init__(TaskType.OCR, name=name)
        self._should_fail = should_fail

    def resource_requirements(self):
        return ResourceRequirement()

    def validate_inputs(self):
        return True

    def execute(self, inputs):
        if self._should_fail:
            return TaskResult(status=TaskStatus.FAILED, error="intentional failure")
        return TaskResult(status=TaskStatus.COMPLETED, output={"from": self.name})


class TestPipelineOrchestrator:
    def test_add_and_run_single_task(self):
        pipeline = PipelineOrchestrator()
        task = DummyTask("single")
        pipeline.add_task(task)
        results = pipeline.run()
        assert results[task.task_id].status == TaskStatus.COMPLETED

    def test_dependency_order(self):
        pipeline = PipelineOrchestrator()
        t1 = DummyTask("first")
        t2 = DummyTask("second")
        id1 = pipeline.add_task(t1)
        pipeline.add_task(t2, depends_on=[id1])
        results = pipeline.run()
        assert all(r.status == TaskStatus.COMPLETED for r in results.values())

    def test_fail_fast_stops_pipeline(self):
        pipeline = PipelineOrchestrator()
        t1 = DummyTask("fail", should_fail=True)
        t2 = DummyTask("skip")
        id1 = pipeline.add_task(t1)
        pipeline.add_task(t2, depends_on=[id1])
        results = pipeline.run(fail_fast=True)
        assert results[t1.task_id].status == TaskStatus.FAILED
        assert results[t2.task_id].status == TaskStatus.CANCELLED

    def test_circular_dependency_detected(self):
        pipeline = PipelineOrchestrator()
        t1 = DummyTask("a")
        t2 = DummyTask("b")
        id1 = pipeline.add_task(t1)
        pipeline.add_task(t2, depends_on=[id1])
        pipeline._dependencies[t1.task_id].append(t2.task_id)
        with pytest.raises(PipelineError, match="Circular"):
            pipeline.run()

    @pytest.mark.parametrize("fail_fast", [True, False])
    def test_failure_blocks_descendants_and_updates_task_states(self, fail_fast):
        pipeline = PipelineOrchestrator()
        failed = DummyTask("failed", should_fail=True)
        child = DummyTask("child")
        grandchild = DummyTask("grandchild")
        independent = DummyTask("independent")
        child.execute = MagicMock()
        grandchild.execute = MagicMock()
        pipeline.add_task(failed)
        pipeline.add_task(child, depends_on=[failed.task_id])
        pipeline.add_task(grandchild, depends_on=[child.task_id])
        pipeline.add_task(independent)

        results = pipeline.run(fail_fast=fail_fast)

        assert results[failed.task_id].status == TaskStatus.FAILED
        assert results[child.task_id].status == TaskStatus.CANCELLED
        assert results[grandchild.task_id].status == TaskStatus.CANCELLED
        expected = TaskStatus.CANCELLED if fail_fast else TaskStatus.COMPLETED
        assert results[independent.task_id].status == expected
        assert all(task.status == results[task.task_id].status for task in pipeline.tasks.values())
        child.execute.assert_not_called()
        grandchild.execute.assert_not_called()

    def test_cancelled_dependency_blocks_execution(self):
        pipeline = PipelineOrchestrator()
        cancelled = DummyTask("cancelled")
        cancelled.execute = MagicMock(return_value=TaskResult(status=TaskStatus.CANCELLED))
        child = DummyTask("child")
        child.execute = MagicMock()
        pipeline.add_task(cancelled)
        pipeline.add_task(child, depends_on=[cancelled.task_id])

        results = pipeline.run(fail_fast=False)

        assert results[child.task_id].status == TaskStatus.CANCELLED
        child.execute.assert_not_called()

    def test_rerun_does_not_retain_previous_success(self):
        pipeline = PipelineOrchestrator()
        first = DummyTask("first")
        second = DummyTask("second")
        pipeline.add_task(first)
        pipeline.add_task(second, depends_on=[first.task_id])
        assert pipeline.run()[second.task_id].status == TaskStatus.COMPLETED

        first._should_fail = True
        assert pipeline.run()[second.task_id].status == TaskStatus.CANCELLED
        assert second.status == TaskStatus.CANCELLED

        first._should_fail = False
        assert pipeline.run()[second.task_id].status == TaskStatus.COMPLETED

    def test_runner_exception_becomes_failed_result(self):
        pipeline = PipelineOrchestrator()
        task = DummyTask()
        pipeline.add_task(task)
        runner = MagicMock()
        runner.run_task.side_effect = RuntimeError("dispatch failed")

        result = pipeline.run(runner=runner)[task.task_id]

        assert result.status == task.status == TaskStatus.FAILED
        assert result.error == "dispatch failed"

    def test_invalid_dependency_does_not_add_task(self):
        pipeline = PipelineOrchestrator()
        task = DummyTask()
        with pytest.raises(PipelineError, match="not found"):
            pipeline.add_task(task, depends_on=["missing"])
        assert pipeline.tasks == {}
        assert pipeline.run() == {}

    def test_duplicate_task_is_rejected(self):
        pipeline = PipelineOrchestrator()
        task = DummyTask()
        pipeline.add_task(task)
        with pytest.raises(PipelineError, match="already exists"):
            pipeline.add_task(task)

    def test_duplicate_dependencies_are_only_counted_once(self):
        pipeline = PipelineOrchestrator()
        first = DummyTask("first")
        second = DummyTask("second")
        pipeline.add_task(first)
        pipeline.add_task(second, depends_on=[first.task_id, first.task_id])
        assert pipeline.run()[second.task_id].status == TaskStatus.COMPLETED

    def test_default_builder_rejects_nonlocal_configuration(self):
        from ryze.config import RyzeConfig
        from ryze.core.pipeline import build_default_pipeline

        config = RyzeConfig(cluster={"mode": "distributed"})
        with pytest.raises(PipelineError, match="remote task submission and result transport"):
            build_default_pipeline("document.pdf", config)

