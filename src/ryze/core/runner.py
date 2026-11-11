"""Task runners for local and distributed execution."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from .task import RyzeTask, TaskResult, TaskStatus, TaskType

logger = logging.getLogger(__name__)


class TaskRunner(ABC):
    """Abstract base class for task runners."""

    @abstractmethod
    def run_task(self, task: RyzeTask, inputs: dict[str, Any]) -> TaskResult:
        """Run a task and return results."""

    @abstractmethod
    def cancel_task(self, task_id: str) -> bool:
        """Cancel a running task."""


class LocalRunner(TaskRunner):
    """Runs tasks in the current process."""

    def __init__(self) -> None:
        self._running_tasks: dict[str, RyzeTask] = {}

    def run_task(self, task: RyzeTask, inputs: dict[str, Any]) -> TaskResult:
        self._running_tasks[task.task_id] = task
        try:
            result = task.run(inputs)
            return result
        finally:
            self._running_tasks.pop(task.task_id, None)

    def cancel_task(self, task_id: str) -> bool:
        task = self._running_tasks.get(task_id)
        if task:
            task.status = TaskStatus.CANCELLED
            return True
        return False


class DistributedRunner(TaskRunner):
    """Run CPU stages locally and reject unsupported remote GPU execution.

    PyLetManager allocates resources but has no task submission/result transport.
    Use LocalRunner explicitly for local training rather than silently falling back.
    """

    # Task types that require a remote execution transport in distributed mode.
    _GPU_TASKS = {TaskType.SFT_TRAIN, TaskType.GRPO_TRAIN, TaskType.EVALUATION}

    def __init__(self, pylet_manager: Any = None) -> None:
        self._local_runner = LocalRunner()
        self._pylet_manager = pylet_manager

    def run_task(self, task: RyzeTask, inputs: dict[str, Any]) -> TaskResult:
        if task.task_type not in self._GPU_TASKS:
            return self._local_runner.run_task(task, inputs)

        if self._pylet_manager is None:
            error = "Distributed GPU execution requires a configured PyLet manager"
        else:
            error = (
                "Distributed GPU execution is unavailable: PyLet resource allocation "
                "does not provide a remote task submission and result transport contract"
            )
        logger.error("Cannot dispatch task %s: %s", task.name, error)
        task.status = TaskStatus.FAILED
        return TaskResult(status=TaskStatus.FAILED, error=error)

    def cancel_task(self, task_id: str) -> bool:
        return self._local_runner.cancel_task(task_id)
