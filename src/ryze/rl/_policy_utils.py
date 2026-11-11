"""Tensor operations shared by the on-policy trainers."""

import torch
import torch.nn.functional as F


def _input_device(model):
    return model.get_input_embeddings().weight.device


def _token_log_probs(logits, input_ids):
    """Log probabilities of the actual next tokens, never vocabulary averages."""
    targets = input_ids[:, 1:].to(logits.device)
    return F.log_softmax(logits[:, :-1].float(), dim=-1).gather(
        -1, targets.unsqueeze(-1)
    ).squeeze(-1)


def _completion_mask(completion_ids, eos_token_id):
    """Include the first EOS action, but exclude all padding following it."""
    if eos_token_id is None:
        return torch.ones_like(completion_ids, dtype=torch.bool)
    eos_ids = torch.as_tensor(eos_token_id, device=completion_ids.device).reshape(-1)
    is_eos = (completion_ids.unsqueeze(-1) == eos_ids).any(dim=-1)
    return is_eos.long().cumsum(dim=-1) - is_eos.long() == 0


def _last_hidden(hidden_states, attention_mask):
    """Select the last real token for either left- or right-padded sequences."""
    positions = torch.arange(attention_mask.shape[1], device=hidden_states.device)
    last_positions = positions.masked_fill(~attention_mask.to(hidden_states.device).bool(), -1).max(dim=1).values
    rows = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    return hidden_states[rows, last_positions]


def _values(value_head, hidden_states, attention_mask, *, detach=False):
    hidden = _last_hidden(hidden_states, attention_mask)
    if detach:
        hidden = hidden.detach()
    parameter = next(value_head.parameters())
    return value_head(hidden.to(device=parameter.device, dtype=parameter.dtype)).squeeze(-1)


def _masked_mean(values, mask):
    mask = mask.to(device=values.device, dtype=values.dtype)
    return (values * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
