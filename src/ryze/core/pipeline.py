"""Pipeline orchestration for Ryze tasks."""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..config import RyzeConfig
from ..exceptions import PipelineError
from .task import ResourceRequirement, RyzeTask, TaskResult, TaskStatus, TaskType

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """Manages a DAG of tasks with dependency-ordered execution."""

    def __init__(self) -> None:
        self._tasks: dict[str, RyzeTask] = {}
        self._dependencies: dict[str, list[str]] = defaultdict(list)
        self._results: dict[str, TaskResult] = {}

    def add_task(self, task: RyzeTask, depends_on: list[str] | None = None) -> str:
        """Add a task to the pipeline. Returns task_id."""
        if task.task_id in self._tasks:
            raise PipelineError(f"Task {task.task_id} already exists in pipeline")
        dependencies = list(dict.fromkeys(depends_on or []))
        for dep_id in dependencies:
            if dep_id not in self._tasks:
                raise PipelineError(f"Dependency {dep_id} not found in pipeline")
        self._tasks[task.task_id] = task
        self._dependencies[task.task_id] = dependencies
        return task.task_id

    def _topological_sort(self) -> list[str]:
        """Return task IDs in dependency order."""
        in_degree: dict[str, int] = {tid: 0 for tid in self._tasks}
        for tid, deps in self._dependencies.items():
            in_degree[tid] = len(deps)

        queue = [tid for tid, deg in in_degree.items() if deg == 0]
        order: list[str] = []

        while queue:
            tid = queue.pop(0)
            order.append(tid)
            for other_tid, deps in self._dependencies.items():
                if tid in deps:
                    in_degree[other_tid] -= 1
                    if in_degree[other_tid] == 0:
                        queue.append(other_tid)

        if len(order) != len(self._tasks):
            raise PipelineError("Circular dependency detected in pipeline")

        return order

    def run(self, runner: Any = None, fail_fast: bool = True) -> dict[str, TaskResult]:
        """Execute all tasks in dependency order."""
        execution_order = self._topological_sort()
        logger.info("Pipeline execution order: %s", [self._tasks[t].name for t in execution_order])
        self._results.clear()
        for task in self._tasks.values():
            task.status = TaskStatus.PENDING

        for task_id in execution_order:
            task = self._tasks[task_id]

            # An unsuccessful prerequisite blocks its descendants, even when
            # independent branches are allowed to continue.
            blocked_dependency = next(
                (
                    dep_id
                    for dep_id in self._dependencies.get(task_id, [])
                    if self._results[dep_id].status != TaskStatus.COMPLETED
                ),
                None,
            )
            if blocked_dependency is not None:
                task.status = TaskStatus.CANCELLED
                self._results[task_id] = TaskResult(
                    status=TaskStatus.CANCELLED,
                    error=f"Dependency {blocked_dependency} did not complete successfully",
                )
                continue

            # Collect outputs from dependencies as inputs
            dep_outputs: dict[str, Any] = {}
            for dep_id in self._dependencies.get(task_id, []):
                dep_result = self._results.get(dep_id)
                if dep_result and dep_result.output:
                    dep_outputs.update(dep_result.output)

            logger.info("Running task: %s", task.name)
            try:
                if runner is not None:
                    result = runner.run_task(task, dep_outputs)
                else:
                    result = task.run(dep_outputs)
            except Exception as exc:
                logger.exception("Runner failed for task %s", task.name)
                result = TaskResult(status=TaskStatus.FAILED, error=str(exc))
            task.status = result.status
            self._results[task_id] = result
            logger.info("Task %s completed: %s", task.name, result.status.value)

            if fail_fast and result.status == TaskStatus.FAILED:
                logger.error("Pipeline halted: task %s failed: %s", task.name, result.error)
                # Mark remaining tasks as cancelled
                idx = execution_order.index(task_id)
                for remaining_id in execution_order[idx + 1:]:
                    if remaining_id not in self._results:
                        self._tasks[remaining_id].status = TaskStatus.CANCELLED
                        self._results[remaining_id] = TaskResult(
                            status=TaskStatus.CANCELLED,
                            error=f"Pipeline halted due to {task.name} failure",
                        )
                break

        return dict(self._results)

    @property
    def tasks(self) -> dict[str, RyzeTask]:
        return dict(self._tasks)

    @property
    def results(self) -> dict[str, TaskResult]:
        return dict(self._results)


def build_default_pipeline(pdf_path: str, config: RyzeConfig | None = None) -> PipelineOrchestrator:
    """Build OXR -> dataset -> SFT -> GRPO preparation -> GRPO -> evaluation.

    GRPO reuses the supervised prompts and references. When SFT auto-merge is
    disabled, preparation still materializes the complete model GRPO requires.
    """
    config = config or RyzeConfig()
    if config.cluster.mode != "local":
        raise PipelineError(
            "The default pipeline requires local mode: distributed execution has no "
            "remote task submission and result transport contract"
        )

    # Defer imports to avoid circular deps and heavy module loading.
    from ..data.dataset import SFTDatasetGenerator
    from ..data.ocr import PDFOCRProcessor
    from ..eval.evaluator import RyzeEvaluator
    from ..rl.grpo_trainer import RyzeGRPOTrainer
    from ..rl.lora_utils import LoRAManager
    from ..rl.sft_lora_trainer import RyzeSFTLoRATrainer

    sft_config = config.training.sft.model_dump()
    grpo_config = config.training.rl.model_dump()
    for training_config in (sft_config, grpo_config):
        lora = training_config.pop("lora")
        for key, value in lora.items():
            name = f"lora_{key}" if key in ("r", "alpha", "dropout") else key
            training_config[name] = value
    grpo_config.update(grpo_config.pop("grpo"))

    pipeline = PipelineOrchestrator()
    output_base = Path(config.data_processing.output_base) / f"{Path(pdf_path).stem}_{uuid.uuid4().hex}"
    ocr_task = PDFOCRProcessor(config.data_processing.ocr.model_dump()).as_task(
        pdf_path=pdf_path,
        output_dir=str(output_base / "markdown"),
    )
    ocr_id = pipeline.add_task(ocr_task)

    dataset_task = SFTDatasetGenerator(config.data_processing.dataset.model_dump()).as_task(
        output_path=str(output_base / "dataset" / "dataset.json"),
    )
    dataset_id = pipeline.add_task(dataset_task, depends_on=[ocr_id])

    sft_task = RyzeSFTLoRATrainer(sft_config).as_task()
    sft_id = pipeline.add_task(sft_task, depends_on=[dataset_id])

    class PrepareGRPOTask(RyzeTask):
        def __init__(self) -> None:
            super().__init__(TaskType.SFT_TRAIN, name="Prepare GRPO model and prompts")

        def resource_requirements(self) -> ResourceRequirement:
            return ResourceRequirement(gpu_count=1, memory_gb=16.0)

        def validate_inputs(self) -> bool:
            return bool(self.inputs.get("train_path"))

        def execute(self, inputs: dict[str, Any]) -> TaskResult:
            merged_path = inputs.get("merged_model_path")
            if not merged_path:
                adapter_path = inputs.get("lora_adapter_path")
                if not adapter_path:
                    return TaskResult(status=TaskStatus.FAILED, error="No SFT model or adapter provided")
                merged_path = str(Path(adapter_path).parent / "merged_model_for_grpo")
                LoRAManager.merge_lora_to_base(
                    base_model_path=sft_config["base_model_name"],
                    lora_adapter_path=adapter_path,
                    output_path=merged_path,
                )
            return TaskResult(
                status=TaskStatus.COMPLETED,
                output={
                    **inputs,
                    "base_model_path": sft_config["base_model_name"],
                    "sft_model_path": merged_path,
                    "merged_model_path": merged_path,
                    "grpo_data_path": inputs.get("grpo_data_path") or inputs["train_path"],
                },
                artifacts=[merged_path],
            )

    prepare_id = pipeline.add_task(PrepareGRPOTask(), depends_on=[dataset_id, sft_id])
    grpo_task = RyzeGRPOTrainer(grpo_config).as_task()
    grpo_id = pipeline.add_task(grpo_task, depends_on=[prepare_id])

    eval_task = RyzeEvaluator(config.evaluation.model_dump()).as_task()
    pipeline.add_task(eval_task, depends_on=[grpo_id])
    return pipeline
