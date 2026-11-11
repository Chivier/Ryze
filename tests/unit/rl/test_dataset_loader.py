"""Tests for ryze.rl.dataset_loader module."""

import json
from unittest.mock import MagicMock, patch

import pytest

import torch


class TestSFTDataset:
    def test_loads_data(self, sample_sft_data):
        with patch("ryze.rl.dataset_loader.SFTDataset.__getitem__", return_value={"input_ids": torch.ones(10)}):
            from ryze.rl.dataset_loader import SFTDataset
            mock_tokenizer = MagicMock()
            mock_tokenizer.pad_token = "<pad>"
            mock_tokenizer.eos_token = "<eos>"
            ds = SFTDataset.__new__(SFTDataset)
            with open(sample_sft_data) as f:
                ds.data = json.load(f)
            ds.tokenizer = mock_tokenizer
            ds.max_length = 128
            assert len(ds) == 3

    def test_dataset_length(self, sample_sft_data):
        from ryze.rl.dataset_loader import SFTDataset
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = "<pad>"
        encoding = MagicMock()
        encoding.__getitem__ = lambda self, k: torch.ones(1, 10, dtype=torch.long)
        encoding.input_ids = torch.ones(1, 10, dtype=torch.long)
        encoding.attention_mask = torch.ones(1, 10, dtype=torch.long)
        mock_tokenizer.return_value = encoding
        ds = SFTDataset(sample_sft_data, mock_tokenizer, max_length=128)
        assert len(ds) == 3


class TestRLDataset:
    def test_loads_data(self, sample_rl_data):
        from ryze.rl.dataset_loader import RLDataset
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = "<pad>"
        encoding = MagicMock()
        encoding.__getitem__ = lambda self, k: torch.ones(1, 10, dtype=torch.long)
        encoding.input_ids = torch.ones(1, 10, dtype=torch.long)
        encoding.attention_mask = torch.ones(1, 10, dtype=torch.long)
        mock_tokenizer.return_value = encoding
        ds = RLDataset(sample_rl_data, mock_tokenizer, max_length=128)
        assert len(ds) == 2


class TestDatasetLoader:
    def test_load_sft_dataset(self, sample_sft_data):
        from ryze.rl.dataset_loader import DatasetLoader
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = "<pad>"
        encoding = MagicMock()
        encoding.__getitem__ = lambda self, k: torch.ones(1, 10, dtype=torch.long)
        encoding.input_ids = torch.ones(1, 10, dtype=torch.long)
        encoding.attention_mask = torch.ones(1, 10, dtype=torch.long)
        mock_tokenizer.return_value = encoding
        loaders = DatasetLoader.load_sft_dataset(sample_sft_data, None, mock_tokenizer, batch_size=2, num_workers=0)
        assert "train" in loaders
        assert "val" not in loaders

    def test_load_sft_with_val(self, sample_sft_data):
        from ryze.rl.dataset_loader import DatasetLoader
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = "<pad>"
        encoding = MagicMock()
        encoding.__getitem__ = lambda self, k: torch.ones(1, 10, dtype=torch.long)
        encoding.input_ids = torch.ones(1, 10, dtype=torch.long)
        encoding.attention_mask = torch.ones(1, 10, dtype=torch.long)
        mock_tokenizer.return_value = encoding
        loaders = DatasetLoader.load_sft_dataset(sample_sft_data, sample_sft_data, mock_tokenizer, batch_size=2, num_workers=0)
        assert "train" in loaders
        assert "val" in loaders

    def test_load_rl_dataset(self, sample_rl_data):
        from ryze.rl.dataset_loader import DatasetLoader
        mock_tokenizer = MagicMock()
        encoding = MagicMock()
        encoding.__getitem__ = lambda self, k: torch.ones(1, 10, dtype=torch.long)
        encoding.input_ids = torch.ones(1, 10, dtype=torch.long)
        encoding.attention_mask = torch.ones(1, 10, dtype=torch.long)
        mock_tokenizer.return_value = encoding
        loader = DatasetLoader.load_rl_dataset(sample_rl_data, mock_tokenizer, batch_size=2, num_workers=0)
        assert loader is not None


def test_sft_masks_prompt_and_padding_but_trains_real_eos(tmp_path, tiny_tokenizer):
    from ryze.rl.dataset_loader import SFTDataset

    path = tmp_path / 'sft.json'
    path.write_text(json.dumps([{'instruction': 'Q', 'output': 'A'}]))
    sample = SFTDataset(str(path), tiny_tokenizer, max_length=64)[0]
    prompt = 'Q\n\nResponse:'
    prompt_length = tiny_tokenizer(prompt)['input_ids'].shape[1] - 1
    assert (sample['labels'][:prompt_length] == -100).all()
    assert (sample['labels'][sample['attention_mask'] == 0] == -100).all()
    last_real = sample['attention_mask'].sum().item() - 1
    assert sample['labels'][last_real].item() == tiny_tokenizer.eos_token_id
    assert (sample['labels'][prompt_length:last_real] != -100).all()
    assert sample['input_ids'].shape == sample['labels'].shape == (64,)


def test_sft_keeps_a_response_target_when_prompt_fills_context(tmp_path, tiny_tokenizer):
    from ryze.rl.dataset_loader import SFTDataset

    path = tmp_path / 'long.json'
    path.write_text(json.dumps([{'instruction': 'long prompt', 'output': 'answer'}]))
    sample = SFTDataset(str(path), tiny_tokenizer, max_length=4)[0]
    assert sample['labels'].tolist()[:3] == [-100, -100, -100]
    assert sample['labels'][-1].item() != -100


def test_rl_honors_prompt_original_reference_and_left_padding(tmp_path, tiny_tokenizer):
    from ryze.rl.dataset_loader import RLDataset

    path = tmp_path / 'rl.json'
    path.write_text(json.dumps([{'prompt': 'Q', 'original_output': 'reference'}]))
    sample = RLDataset(str(path), tiny_tokenizer, max_length=8)[0]
    assert sample['prompt'] == 'Q'
    assert sample['reference_output'] == 'reference'
    assert sample['attention_mask'].tolist() == [0, 0, 0, 0, 0, 1, 1, 1]
    assert sample['input_ids'][-1].item() == tiny_tokenizer.eos_token_id


@pytest.mark.parametrize('records', [
    {'instruction': 'not an array', 'output': 'A'},
    [{'instruction': 'Q'}],
    [{'instruction': 'Q', 'output': None}],
])
def test_sft_rejects_incompatible_training_schema(tmp_path, tiny_tokenizer, records):
    from ryze.rl.dataset_loader import SFTDataset

    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        SFTDataset(str(path), tiny_tokenizer)
