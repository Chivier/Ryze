"""Dataset Loader for Training"""
import json
import logging
from typing import Dict, Optional

import torch

from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


def _load_records(data_path: str, *, supervised: bool = False):
    with open(data_path, 'r', encoding='utf-8') as f:
        records = json.load(f)
    if not isinstance(records, list) or not records:
        raise ValueError(f"{data_path} must contain a non-empty JSON array of training records")
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"Record {index} in {data_path} must be an object")
        for field in ('instruction', 'input', 'output', 'prompt', 'original_output'):
            if field in item and not isinstance(item[field], str):
                raise ValueError(f"Record {index} field '{field}' must be a string")
        if supervised and 'output' not in item:
            raise ValueError(f"Record {index} is missing the supervised 'output' field")
        if not item.get('prompt') and not item.get('instruction'):
            raise ValueError(f"Record {index} requires a non-empty instruction or prompt")
    return records


def _format_prompt(item):
    if item.get('prompt'):
        return item['prompt']
    instruction = item.get('instruction', '')
    input_text = item.get('input', '')
    if input_text:
        return f"{instruction}\n\nInput: {input_text}\n\nResponse:"
    return f"{instruction}\n\nResponse:"


class SFTDataset(Dataset):
    """Dataset for Supervised Fine-Tuning"""

    def __init__(self, data_path: str, tokenizer, max_length: int = 2048):
        self.tokenizer = tokenizer
        self.max_length = max_length

        if max_length < 2:
            raise ValueError("SFT max_length must allow context and a response token")
        self.data = _load_records(data_path, supervised=True)

        logger.info(f"Loaded {len(self.data)} samples from {data_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = _format_prompt(item)

        # Encode the two segments once so boundary merges and tokenizer-added EOS
        # tokens cannot shift the response mask.
        prompt_ids = self.tokenizer(
            prompt, add_special_tokens=True, return_tensors='pt'
        )['input_ids'][0]
        eos_id = self.tokenizer.eos_token_id
        if eos_id is not None and prompt_ids.numel() and prompt_ids[-1].item() == eos_id:
            prompt_ids = prompt_ids[:-1]
        response_ids = self.tokenizer(
            f" {item['output']}", add_special_tokens=False, return_tensors='pt'
        )['input_ids'][0]
        if eos_id is not None and (not response_ids.numel() or response_ids[-1].item() != eos_id):
            response_ids = torch.cat((response_ids, torch.tensor([eos_id], dtype=torch.long)))
        if not response_ids.numel():
            raise ValueError(f"Record {idx} has no response tokens or EOS token")

        # Reserve a supervised token even when the prompt reaches the length limit.
        prompt_ids = prompt_ids[:self.max_length - 1]
        token_ids = torch.cat((prompt_ids, response_ids))[:self.max_length]
        input_ids = torch.full((self.max_length,), self.tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros(self.max_length, dtype=torch.long)
        input_ids[:len(token_ids)] = token_ids
        attention_mask[:len(token_ids)] = 1
        labels = input_ids.clone()
        labels[:len(prompt_ids)] = -100
        labels[attention_mask == 0] = -100

        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}


class RLDataset(Dataset):
    """Dataset for Reinforcement Learning"""

    def __init__(self, data_path: str, tokenizer, max_length: int = 1024):
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.data = _load_records(data_path)

        logger.info(f"Loaded {len(self.data)} samples for RL training")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        prompt = _format_prompt(item)

        encoding = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors='pt'
        )

        # Decoder-only generation must start at a real prompt token, not right padding.
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        padding = self.max_length - input_ids.numel()
        input_ids = torch.cat((input_ids.new_full((padding,), self.tokenizer.pad_token_id), input_ids))
        attention_mask = torch.cat((attention_mask.new_zeros(padding), attention_mask))
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'prompt': prompt,
            'reference_output': item.get('output', item.get('original_output', ''))
        }


class DatasetLoader:
    """Utility class to load datasets for training"""

    @staticmethod
    def load_sft_dataset(
        train_path: str,
        val_path: Optional[str],
        tokenizer,
        batch_size: int = 8,
        max_length: int = 2048,
        num_workers: int = 4
    ) -> Dict[str, DataLoader]:
        """Load SFT training datasets"""
        train_dataset = SFTDataset(train_path, tokenizer, max_length)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers
        )

        loaders = {'train': train_loader}

        if val_path:
            val_dataset = SFTDataset(val_path, tokenizer, max_length)
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers
            )
            loaders['val'] = val_loader

        return loaders

    @staticmethod
    def load_rl_dataset(
        data_path: str,
        tokenizer,
        batch_size: int = 4,
        max_length: int = 1024,
        num_workers: int = 4
    ) -> DataLoader:
        """Load RL training dataset"""
        dataset = RLDataset(data_path, tokenizer, max_length)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers
        )
