"""Regression tests for sequence/action tensor boundaries."""

import torch


def test_log_probabilities_gather_shifted_sampled_actions():
    from ryze.rl._policy_utils import _token_log_probs

    logits = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    ids = torch.tensor([[1, 3, 2]])
    result = _token_log_probs(logits, ids)
    expected = torch.stack((logits[0, 0].log_softmax(-1)[3], logits[0, 1].log_softmax(-1)[2]))
    torch.testing.assert_close(result[0], expected)


def test_completion_mask_keeps_first_eos_even_when_eos_is_pad():
    from ryze.rl._policy_utils import _completion_mask

    completion_ids = torch.tensor([[3, 2, 2], [4, 5, 2]])
    assert _completion_mask(completion_ids, 2).tolist() == [[True, True, False], [True, True, True]]
    assert _completion_mask(torch.tensor([[3, 7, 2]]), [2, 7]).tolist() == [[True, True, False]]


def test_terminal_value_indexes_last_unmasked_token_for_either_padding_side():
    from ryze.rl._policy_utils import _last_hidden

    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4, 1)
    mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]])
    assert _last_hidden(hidden, mask).squeeze(-1).tolist() == [1., 7.]


def test_masked_actions_have_no_policy_gradient():
    from ryze.rl._policy_utils import _masked_mean

    values = torch.tensor([[1., 2., 3.]], requires_grad=True)
    _masked_mean(values, torch.tensor([[False, True, False]])).sum().backward()
    assert values.grad.tolist() == [[0., 1., 0.]]
