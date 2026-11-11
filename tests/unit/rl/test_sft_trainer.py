"""Regression coverage shared by both SFT dataset generators."""

import json
from unittest.mock import MagicMock, patch

import pytest
import torch


@pytest.mark.parametrize('use_lora', [False, True])
def test_generation_slices_token_prefix_and_accepts_basename_output(tmp_path, monkeypatch, use_lora):
    from ryze.rl.sft_lora_trainer import RyzeSFTLoRATrainer
    from ryze.rl.sft_trainer import RyzeSFTTrainer

    monkeypatch.chdir(tmp_path)
    source = tmp_path / 'input.json'
    source.write_text(json.dumps([{'instruction': 'Q', 'output': 'reference'}]))
    tokenizer = MagicMock()
    tokenizer.pad_token = None
    tokenizer.eos_token = '<eos>'
    tokenizer.pad_token_id = 2
    tokenizer.return_value = {
        'input_ids': torch.tensor([[1, 4, 7]]),
        'attention_mask': torch.ones(1, 3, dtype=torch.long),
    }

    def decode(ids, **kwargs):
        assert ids.tolist() == [3, 2]
        return 'Keep Response: intact'

    tokenizer.decode.side_effect = decode
    model = MagicMock()
    model.device = torch.device('cpu')
    model.generate.return_value = torch.tensor([[1, 4, 7, 3, 2]])
    with patch('transformers.AutoTokenizer.from_pretrained', return_value=tokenizer), \
            patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=model):
        trainer = RyzeSFTLoRATrainer() if use_lora else RyzeSFTTrainer()
        trainer.generate_rl_dataset('model', str(source), 'rl.json')

    records = json.loads((tmp_path / 'rl.json').read_text())
    assert records[0]['sft_output'] == 'Keep Response: intact'
    assert records[0]['original_output'] == 'reference'
    assert tokenizer.pad_token == '<eos>'


def test_full_sft_retains_fp32_weights_for_trainer_amp():
    from ryze.rl.sft_trainer import RyzeSFTTrainer

    with patch('ryze.rl.sft_trainer.torch.cuda.is_available', return_value=True), \
            patch('ryze.rl.sft_trainer.AutoTokenizer'), \
            patch('ryze.rl.sft_trainer.AutoModelForCausalLM') as model_class:
        trainer = RyzeSFTTrainer()
        trainer.load_model()
        assert model_class.from_pretrained.call_args.kwargs['torch_dtype'] == torch.float32
        assert trainer.model.config.use_cache is False
