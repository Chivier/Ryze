"""Small local models/tokenizers for training behavior regressions."""

from types import SimpleNamespace

import pytest
import torch


class TinyTokenizer:
    pad_token_id = eos_token_id = 2
    bos_token_id = 1
    pad_token = eos_token = "<eos>"

    def __call__(self, text, *, add_special_tokens=True, truncation=False,
                 max_length=None, padding=False, return_tensors=None):
        # Deliberately do not support retokenizing decoded rollout batches.
        assert isinstance(text, str)
        ids = [3 + ord(character) % 5 for character in text]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        if truncation:
            ids = ids[:max_length]
        mask = [1] * len(ids)
        if padding == 'max_length':
            mask += [0] * (max_length - len(ids))
            ids += [self.pad_token_id] * (max_length - len(ids))
        return {
            'input_ids': torch.tensor([ids], dtype=torch.long),
            'attention_mask': torch.tensor([mask], dtype=torch.long),
        }

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(str(token) for token in ids.tolist() if token not in (1, 2))


class TinyPolicy(torch.nn.Module):
    def __init__(self, completions):
        super().__init__()
        self.embeddings = torch.nn.Embedding(8, 4)
        self.logits_by_position = torch.nn.Parameter(torch.zeros(256, 8))
        self.config = SimpleNamespace(hidden_size=4)
        self.completions = completions
        self.generated_count = 0
        self.forward_inputs = []
        self.generated_batches = []

    def get_input_embeddings(self):
        return self.embeddings

    def get_output_embeddings(self):
        return self.embeddings

    def forward(self, input_ids, attention_mask, output_hidden_states=False, position_ids=None):
        self.forward_inputs.append((input_ids.detach().clone(), attention_mask.detach().clone(), position_ids))
        logits = self.logits_by_position[:input_ids.shape[1]].unsqueeze(0).expand(input_ids.shape[0], -1, -1)
        return SimpleNamespace(logits=logits, hidden_states=(self.embeddings(input_ids),))

    def generate(self, input_ids, attention_mask, **kwargs):
        completions = []
        for _ in range(len(input_ids)):
            completions.append(self.completions[self.generated_count % len(self.completions)])
            self.generated_count += 1
        width = max(map(len, completions))
        completion_ids = input_ids.new_tensor([tokens + [2] * (width - len(tokens)) for tokens in completions])
        generated = torch.cat((input_ids, completion_ids), dim=1)
        self.generated_batches.append(generated.detach().clone())
        return generated


@pytest.fixture
def tiny_tokenizer():
    return TinyTokenizer()


@pytest.fixture
def tiny_policy_factory():
    return TinyPolicy
