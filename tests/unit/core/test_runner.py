"""Tests for ryze.core.runner module."""

from unittest.mock import MagicMock

import pytest

from ryze.core.runner import DistributedRunner, LocalRunner
from ryze.core.task import ResourceRequirement, RyzeTask, TaskResult, TaskStatus, TaskType


class SimpleTask(RyzeTask):
    def resource_requirements(self):
        return ResourceRequirement(gpu_count=1)

    def validate_inputs(self):
        return True

    def execute(self, inputs):
        return TaskResult(status=TaskStatus.COMPLETED, output={"done": True})


class TestLocalRunner:
    def test_run_task_completes(self):
        runner = LocalRunner()
        task = SimpleTask(TaskType.OCR)
        result = runner.run_task(task, {})
        assert result.status == TaskStatus.COMPLETED

    def test_cancel_unknown_task(self):
        runner = LocalRunner()
        assert runner.cancel_task("nonexistent") is False

    def test_cancellation_is_not_overwritten_by_execute_result(self):
        runner = LocalRunner()
        task = SimpleTask(TaskType.OCR)

        def execute(inputs):
            assert runner.cancel_task(task.task_id) is True
            return TaskResult(status=TaskStatus.COMPLETED, output={"should_not_publish": True})

        task.execute = execute
        result = runner.run_task(task, {})

        assert result.status == task.status == TaskStatus.CANCELLED
        assert result.output == {}
        assert runner.cancel_task(task.task_id) is False

    def test_cancellation_during_validation_prevents_execution(self):
        runner = LocalRunner()
        task = SimpleTask(TaskType.OCR)

        def validate_inputs():
            assert runner.cancel_task(task.task_id) is True
            return True

        task.validate_inputs = validate_inputs
        task.execute = MagicMock()
        result = runner.run_task(task, {})

        assert result.status == task.status == TaskStatus.CANCELLED
        task.execute.assert_not_called()


class TestDistributedRunner:
    def test_cpu_task_runs_locally(self):
        runner = DistributedRunner(pylet_manager=MagicMock())
        task = SimpleTask(TaskType.OCR)  # OCR is not a GPU task
        result = runner.run_task(task, {})
        assert result.status == TaskStatus.COMPLETED

    @pytest.mark.parametrize("task_type", [TaskType.SFT_TRAIN, TaskType.GRPO_TRAIN, TaskType.EVALUATION])
    @pytest.mark.parametrize("has_manager", [True, False])
    def test_gpu_task_fails_without_remote_transport(self, task_type, has_manager):
        manager = MagicMock() if has_manager else None
        runner = DistributedRunner(pylet_manager=manager)
        task = SimpleTask(task_type)
        task.execute = MagicMock()

        result = runner.run_task(task, {})

        assert result.status == task.status == TaskStatus.FAILED
        assert "Distributed GPU execution" in result.error
        task.execute.assert_not_called()
        if manager is not None:
            manager.acquire_instance.assert_not_called()
            manager.release_instance.assert_not_called()

    def test_cancel_unknown_task_does_not_release_cluster_resources(self):
        manager = MagicMock()
        runner = DistributedRunner(pylet_manager=manager)

        assert runner.cancel_task("unknown") is False
        manager.release_instance.assert_not_called()
