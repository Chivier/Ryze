"""Tests for ryze.core.task module."""

from unittest.mock import MagicMock

from ryze.core.task import ResourceRequirement, RyzeTask, TaskResult, TaskStatus, TaskType


class ConcreteTask(RyzeTask):
    def resource_requirements(self):
        return ResourceRequirement(gpu_count=1, memory_gb=8.0)

    def validate_inputs(self):
        return "required_key" in self.inputs

    def execute(self, inputs):
        return TaskResult(status=TaskStatus.COMPLETED, output={"result": "ok"})


class FailingTask(RyzeTask):
    def resource_requirements(self):
        return ResourceRequirement()

    def validate_inputs(self):
        return True

    def execute(self, inputs):
        raise RuntimeError("something broke")


class TestRyzeTask:
    def test_task_id_format(self):
        task = ConcreteTask(TaskType.SFT_TRAIN, inputs={"required_key": True})
        assert task.task_id.startswith("sft_train_")
        assert len(task.task_id) == len("sft_train_") + 8

    def test_status_lifecycle(self):
        task = ConcreteTask(TaskType.OCR, inputs={"required_key": True})
        assert task.status == TaskStatus.PENDING
        result = task.run()
        assert result.status == TaskStatus.COMPLETED
        assert task.status == TaskStatus.COMPLETED

    def test_validation_failure(self):
        task = ConcreteTask(TaskType.OCR, inputs={})
        result = task.run()
        assert result.status == TaskStatus.FAILED
        assert "validation failed" in result.error

    def test_execution_exception(self):
        task = FailingTask(TaskType.OCR)
        result = task.run()
        assert result.status == TaskStatus.FAILED
        assert "something broke" in result.error
        assert result.duration_s > 0

    def test_to_dict_serialization(self):
        task = ConcreteTask(TaskType.EVALUATION, inputs={"required_key": True}, name="test-eval")
        d = task.to_dict()
        assert d["task_type"] == "evaluation"
        assert d["name"] == "test-eval"
        assert d["status"] == "pending"

    def test_runtime_inputs_are_validated_without_persisting_them(self):
        task = ConcreteTask(TaskType.OCR)
        original_inputs = task.inputs
        task.execute = MagicMock(return_value=TaskResult(status=TaskStatus.COMPLETED))

        result = task.run({"required_key": True, "upstream": "value"})

        assert result.status == TaskStatus.COMPLETED
        task.execute.assert_called_once_with({"required_key": True, "upstream": "value"})
        assert task.inputs is original_inputs
        assert task.inputs == {}
        assert task.run().status == TaskStatus.FAILED

    def test_validation_exception_is_a_failed_result(self):
        task = ConcreteTask(TaskType.OCR)
        task.validate_inputs = MagicMock(side_effect=RuntimeError("validation crashed"))
        task.execute = MagicMock()

        result = task.run()

        assert result.status == task.status == TaskStatus.FAILED
        assert result.error == "validation crashed"
        assert result.duration_s >= 0
        task.execute.assert_not_called()

    def test_progress_is_reset_on_rerun(self):
        task = ConcreteTask(TaskType.OCR, inputs={"required_key": True})
        task.report_progress(0.75)

        task.run()

        assert task.to_dict()["progress"] == 0.0
