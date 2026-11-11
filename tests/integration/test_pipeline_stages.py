"""Integration tests for pipeline stages."""

from unittest.mock import MagicMock

import pytest

from ryze.config import RyzeConfig
from ryze.core.pipeline import PipelineOrchestrator, build_default_pipeline
from ryze.core.task import ResourceRequirement, RyzeTask, TaskResult, TaskStatus, TaskType


class StageTask(RyzeTask):
    def __init__(self, task_type, name, output_key, output_value):
        super().__init__(task_type, name=name)
        self._output_key = output_key
        self._output_value = output_value

    def resource_requirements(self):
        return ResourceRequirement()

    def validate_inputs(self):
        return True

    def execute(self, inputs):
        return TaskResult(
            status=TaskStatus.COMPLETED,
            output={self._output_key: self._output_value, **inputs},
        )


class TestPipelineStages:
    def test_two_stage_pipeline(self):
        pipeline = PipelineOrchestrator()
        t1 = StageTask(TaskType.OCR, "ocr", "markdown_path", "/tmp/doc.md")
        t2 = StageTask(TaskType.DATASET_GEN, "dataset", "dataset_path", "/tmp/dataset.json")
        id1 = pipeline.add_task(t1)
        pipeline.add_task(t2, depends_on=[id1])
        results = pipeline.run()
        # t2 should have received t1's output
        assert results[t2.task_id].output["markdown_path"] == "/tmp/doc.md"

    def test_three_stage_chain(self):
        pipeline = PipelineOrchestrator()
        t1 = StageTask(TaskType.OCR, "step1", "step1_out", "v1")
        t2 = StageTask(TaskType.SFT_TRAIN, "step2", "step2_out", "v2")
        t3 = StageTask(TaskType.EVALUATION, "step3", "step3_out", "v3")
        id1 = pipeline.add_task(t1)
        id2 = pipeline.add_task(t2, depends_on=[id1])
        pipeline.add_task(t3, depends_on=[id2])
        results = pipeline.run()
        assert all(r.status == TaskStatus.COMPLETED for r in results.values())

    def test_parallel_independent_tasks(self):
        pipeline = PipelineOrchestrator()
        t1 = StageTask(TaskType.OCR, "branch_a", "a", "1")
        t2 = StageTask(TaskType.OCR, "branch_b", "b", "2")
        t3 = StageTask(TaskType.DATASET_GEN, "merge", "c", "3")
        id1 = pipeline.add_task(t1)
        id2 = pipeline.add_task(t2)
        pipeline.add_task(t3, depends_on=[id1, id2])
        results = pipeline.run()
        assert all(r.status == TaskStatus.COMPLETED for r in results.values())

    @pytest.mark.parametrize("has_merged,merge_fails", [(True, False), (False, False), (False, True)])
    def test_default_pipeline_connects_real_stage_contracts(self, tmp_path, monkeypatch, has_merged, merge_fails):
        config = RyzeConfig(
            data_processing={
                "output_base": str(tmp_path / "data"),
                "ocr": {"base_url": "http://oxr.test", "api_key": "configured-key", "timeout": 12},
            },
            training={
                "sft": {"base_model_name": "base-model", "auto_merge": has_merged, "lora": {"r": 7, "alpha": 14}},
                "rl": {"auto_merge": False, "lora": {"r": 5}, "grpo": {"num_samples_per_prompt": 6}},
            },
            evaluation={"output_dir": str(tmp_path / "eval")},
        )
        train_path = str(tmp_path / "dataset" / "train.json")
        val_path = str(tmp_path / "dataset" / "val.json")
        adapter_path = str(tmp_path / "sft" / "adapter")
        existing_merged = str(tmp_path / "sft" / "merged") if has_merged else None

        def stage(task_type, name, output):
            task = StageTask(task_type, name, "unused", None)
            task.execute = MagicMock(return_value=TaskResult(status=TaskStatus.COMPLETED, output=output))
            return task

        ocr = stage(TaskType.OCR, "ocr", {"markdown_dir": str(tmp_path / "markdown")})
        dataset = stage(TaskType.DATASET_GEN, "dataset", {"train_path": train_path, "val_path": val_path})
        sft = stage(TaskType.SFT_TRAIN, "sft", {"lora_adapter_path": adapter_path, "merged_model_path": existing_merged})
        grpo = stage(TaskType.GRPO_TRAIN, "grpo", {"final_lora_path": str(tmp_path / "grpo" / "adapter")})
        evaluation = stage(TaskType.EVALUATION, "evaluation", {"evaluated": True})
        factories = {}
        for module, name, task in [
            ("ryze.data.ocr", "PDFOCRProcessor", ocr),
            ("ryze.data.dataset", "SFTDatasetGenerator", dataset),
            ("ryze.rl.sft_lora_trainer", "RyzeSFTLoRATrainer", sft),
            ("ryze.rl.grpo_trainer", "RyzeGRPOTrainer", grpo),
            ("ryze.eval.evaluator", "RyzeEvaluator", evaluation),
        ]:
            factory = MagicMock()
            factory.return_value.as_task.return_value = task
            monkeypatch.setattr(f"{module}.{name}", factory)
            factories[name] = factory
        merge = MagicMock(side_effect=RuntimeError("merge failed") if merge_fails else None)
        monkeypatch.setattr("ryze.rl.lora_utils.LoRAManager.merge_lora_to_base", merge)

        pipeline = build_default_pipeline("document.pdf", config)
        results = pipeline.run()


        if merge_fails:
            assert any(result.status == TaskStatus.FAILED and result.error == "merge failed" for result in results.values())
            assert grpo.status == evaluation.status == TaskStatus.CANCELLED
            grpo.execute.assert_not_called()
            evaluation.execute.assert_not_called()
        else:
            assert all(result.status == TaskStatus.COMPLETED for result in results.values())
            grpo_inputs = grpo.execute.call_args.args[0]
            assert grpo_inputs["train_path"] == train_path
            assert grpo_inputs["val_path"] == val_path
            assert grpo_inputs["grpo_data_path"] == train_path
            assert grpo_inputs["lora_adapter_path"] == adapter_path
            expected_merged = existing_merged or str(tmp_path / "sft" / "merged_model_for_grpo")
            assert grpo_inputs["sft_model_path"] == expected_merged
            assert grpo_inputs["merged_model_path"] == expected_merged

        if has_merged:
            merge.assert_not_called()
        else:
            merge.assert_called_once_with(
                base_model_path="base-model", lora_adapter_path=adapter_path,
                output_path=str(tmp_path / "sft" / "merged_model_for_grpo"),
            )


def test_default_pipeline_isolates_documents_and_empty_validation(tmp_path):
    import json
    from pathlib import Path

    import respx

    pdf = tmp_path / "document.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF")
    config = RyzeConfig(data_processing={
        "output_base": str(tmp_path / "data"),
        "ocr": {"base_url": "http://oxr.test/v1"},
    })
    contents = [
        "First document explains the scientific method and controlled experiments.",
        "Second document describes neural networks and supervised machine learning.",
    ]
    saved = []
    with respx.mock:
        endpoint = respx.post("http://oxr.test/v1/parse/sync")
        for content in contents:
            endpoint.respond(json={
                "code": 0,
                "data": {"result": {"outputs": {
                    "markdown": content, "json": {"pages": [{"blocks": []}]}},
                }},
            })
            tasks = list(build_default_pipeline(str(pdf), config).tasks.values())
            parsed = tasks[0].run()
            dataset = tasks[1].run(parsed.output)
            assert dataset.status == TaskStatus.COMPLETED
            assert dataset.output["val_path"] is None
            saved.append(dataset.output["train_path"])
    assert saved[0] != saved[1]
    for path, content in zip(saved, contents):
        assert json.loads(Path(path).read_text())[0]["input"] == content
