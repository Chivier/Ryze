"""Tests for ryze.data.dataset module."""

import json
from pathlib import Path

import pytest

from ryze.core.task import TaskStatus
from ryze.data.dataset import SFTDatasetGenerator


class TestSFTDatasetGenerator:

    def test_chunk_text_basic(self):
        gen = SFTDatasetGenerator({"min_text_length": 5})
        text = " ".join(["word"] * 100)
        chunks = gen.chunk_text(text, chunk_size=50)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) >= 5

    def test_chunk_text_short_input(self):
        gen = SFTDatasetGenerator({"min_text_length": 5})
        chunks = gen.chunk_text("short", chunk_size=100)
        assert len(chunks) == 1

    def test_chunk_text_below_min_length(self):
        gen = SFTDatasetGenerator({"min_text_length": 1000})
        chunks = gen.chunk_text("too short", chunk_size=100)
        assert len(chunks) == 0

    def test_generate_qa_pairs(self):
        gen = SFTDatasetGenerator({"min_text_length": 10})
        text = "This is a long enough document. It has multiple sentences. It discusses important topics."
        pairs = gen.generate_qa_pairs(text)
        assert len(pairs) > 0
        for pair in pairs:
            assert "instruction" in pair
            assert "input" in pair
            assert "output" in pair

    def test_create_dataset(self, sample_markdown_dir, tmp_path):
        gen = SFTDatasetGenerator({"min_text_length": 10})
        output_path = str(tmp_path / "dataset.json")
        metadata = gen.create_dataset(sample_markdown_dir, output_path)
        assert metadata["processed_files"] == 2
        assert metadata["total_qa_pairs"] > 0
        assert metadata["train_samples"] + metadata["val_samples"] == metadata["total_qa_pairs"]


def test_cjk_chunks_are_bounded_without_losing_characters():
    generator = SFTDatasetGenerator({"min_text_length": 1, "max_text_length": 10})
    text = "这是没有空格的中文科学文档" * 5
    chunks = generator.chunk_text(text, chunk_size=10)
    assert "".join(chunks) == text
    assert all(len(chunk) <= 10 for chunk in chunks)


def test_single_sample_is_trainable_and_markdown_is_preserved(tmp_path):
    directory = tmp_path / "markdown"
    directory.mkdir()
    source = directory / "science.md"
    content = "# Science\n\n$x_i * y$\n\n```python\nx_y = a * b\n```"
    source.write_text(content)
    generator = SFTDatasetGenerator({"min_text_length": 1})
    metadata = generator.create_dataset(str(directory), str(tmp_path / "data"))
    train = json.loads(Path(metadata["train_path"]).read_text())
    assert train[0]["input"] == content
    assert metadata["train_samples"] == 1
    assert metadata["val_samples"] == 0
    assert metadata["train_path"] != metadata["val_path"]


def test_dataset_task_does_not_overwrite_upstream_markdown(tmp_path):
    directory = tmp_path / "markdown"
    directory.mkdir()
    source = directory / "document.md"
    content = "This scientific document provides enough content for dataset generation."
    source.write_text(content)
    output = tmp_path / "dataset" / "custom.json"
    task = SFTDatasetGenerator().as_task(output_path=str(output))
    result = task.run({"output_path": str(source), "markdown_dir": str(directory)})
    assert result.status == TaskStatus.COMPLETED
    assert source.read_text() == content
    assert result.output["train_path"] == str(output.with_name("custom_train.json"))
    assert json.loads(Path(result.output["train_path"]).read_text())[0]["input"] == content
    assert result.output["val_path"] is None


def test_no_samples_is_a_failure(tmp_path):
    with pytest.raises(ValueError, match="No training samples"):
        SFTDatasetGenerator().create_dataset(str(tmp_path), str(tmp_path / "data.json"))
