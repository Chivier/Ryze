"""Tests for ryze.eval.evaluator module."""

from unittest.mock import MagicMock, patch


class TestRyzeEvaluator:
    def test_init_defaults(self):
        from ryze.eval.evaluator import RyzeEvaluator
        evaluator = RyzeEvaluator()
        assert evaluator.max_new_tokens == 256
        assert evaluator.temperature == 0.7

    @patch("ryze.eval.evaluator.AutoModelForCausalLM")
    @patch("ryze.eval.evaluator.AutoTokenizer")
    def test_generate_response(self, mock_tok, mock_model_cls):
        import torch

        from ryze.eval.evaluator import RyzeEvaluator

        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = "<pad>"
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token = "<eos>"
        inputs = {"input_ids": torch.ones(1, 5, dtype=torch.long), "attention_mask": torch.ones(1, 5, dtype=torch.long)}
        mock_tokenizer.return_value = inputs
        mock_tokenizer.decode.return_value = "Generated text"
        mock_tok.from_pretrained.return_value = mock_tokenizer

        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generate.return_value = torch.ones(1, 10, dtype=torch.long)
        mock_model_cls.from_pretrained.return_value = mock_model

        evaluator = RyzeEvaluator()
        evaluator.model = mock_model
        evaluator.tokenizer = mock_tokenizer
        response = evaluator.generate_response("test prompt")
        assert isinstance(response, str)

    def test_as_task_creates_eval_task(self):
        from ryze.core.task import TaskType
        from ryze.eval.evaluator import RyzeEvaluator
        evaluator = RyzeEvaluator()
        task = evaluator.as_task(model_path="test_model")
        assert task.task_type == TaskType.EVALUATION

    def test_rows_without_ids_keep_their_own_generated_outputs(self, tmp_path):
        from ryze.eval.evaluator import RyzeEvaluator

        evaluator = RyzeEvaluator({"benchmarks_dir": str(tmp_path), "output_dir": str(tmp_path / "results")})
        evaluator.benchmark_runner.create_custom_benchmark("no_ids", {
            "test": [
                {"instruction": "First?", "input": "", "expected_output": "first"},
                {"instruction": "Second?", "input": "", "expected_output": "second"},
            ],
        })
        evaluator.load_model = MagicMock()
        evaluator.generate_response = MagicMock(side_effect=["first", "second"])

        results = evaluator.evaluate_model("test-model", "no_ids")

        split = results["results_by_split"]["test"]
        assert [row["model_output"] for row in split["detailed_results"]] == ["first", "second"]
        assert split["metrics"]["exact_match"] == 1.0

    def test_comparison_preserves_models_with_same_directory_name(self, tmp_path):
        from ryze.eval.evaluator import RyzeEvaluator

        evaluator = RyzeEvaluator({"output_dir": str(tmp_path)})
        first = {"results_by_split": {}}
        second = {"results_by_split": {}}
        evaluator.evaluate_model = MagicMock(side_effect=[first, second])

        results = evaluator.compare_models(["sft/merged_model", "grpo/merged_model"], "benchmark")

        assert results["models"] == {"sft/merged_model": first, "grpo/merged_model": second}
        assert results["models"]["sft/merged_model"] is first
        assert results["models"]["grpo/merged_model"] is second

    def test_task_evaluates_unmerged_grpo_adapter(self):
        from ryze.core.task import TaskStatus
        from ryze.eval.evaluator import RyzeEvaluator

        evaluator = RyzeEvaluator()
        evaluator.evaluate_model = MagicMock(return_value={"evaluated": True})
        task = evaluator.as_task()

        result = task.run({"merged_model_path": None, "final_lora_path": "grpo/adapter"})

        assert result.status == TaskStatus.COMPLETED
        evaluator.evaluate_model.assert_called_once_with("grpo/adapter", "general_qa")

    def test_loading_adapter_uses_its_recorded_base_model(self, tmp_path):
        from ryze.eval.evaluator import RyzeEvaluator

        (tmp_path / "adapter_config.json").write_text("{}")
        model = MagicMock()
        tokenizer = MagicMock()
        evaluator = RyzeEvaluator()
        with patch("peft.PeftConfig.from_pretrained") as load_config, patch(
            "ryze.rl.lora_utils.LoRAManager.load_lora_model", return_value=(model, tokenizer)
        ) as load_adapter:
            load_config.return_value.base_model_name_or_path = "sft/merged_model"
            evaluator.load_model(str(tmp_path))

        load_adapter.assert_called_once_with(base_model_path="sft/merged_model", lora_adapter_path=str(tmp_path))
        assert evaluator.model is model
        assert evaluator.tokenizer is tokenizer
        model.eval.assert_called_once()

    def test_missing_benchmark_fails_before_model_allocation(self, tmp_path):
        import pytest

        from ryze.eval.evaluator import RyzeEvaluator

        evaluator = RyzeEvaluator({"benchmarks_dir": str(tmp_path)})
        evaluator.load_model = MagicMock()
        with pytest.raises(FileNotFoundError):
            evaluator.evaluate_model("test-model", "missing")
        evaluator.load_model.assert_not_called()
