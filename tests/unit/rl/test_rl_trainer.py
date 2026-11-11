"""PPO sampled-action and terminal-reward regressions."""

import torch


def test_advantages_do_not_link_unrelated_batch_episodes():
    from ryze.rl.rl_trainer import RyzeRLTrainer

    trainer = RyzeRLTrainer()
    values = torch.tensor([0.5, 0.25], requires_grad=True)
    advantages, returns = trainer.compute_advantages(torch.tensor([1., 4.]), values)
    torch.testing.assert_close(advantages, torch.tensor([0.5, 3.75]))
    torch.testing.assert_close(returns, torch.tensor([1., 4.]))
    assert not advantages.requires_grad
    assert not returns.requires_grad


def _configured_ppo(tiny_policy_factory, tiny_tokenizer, completions):
    from ryze.rl.rl_trainer import RyzeRLTrainer

    trainer = RyzeRLTrainer({'ppo_epochs': 1})
    trainer.device = torch.device('cpu')
    trainer.model = tiny_policy_factory(completions)
    trainer.tokenizer = tiny_tokenizer
    trainer.value_head = torch.nn.Linear(4, 1)
    torch.nn.init.zeros_(trainer.value_head.weight)
    torch.nn.init.zeros_(trainer.value_head.bias)
    trainer.optimizer = torch.optim.SGD(
        list(trainer.model.parameters()) + list(trainer.value_head.parameters()), lr=0.05
    )
    trainer.compute_rewards = lambda responses, prompts: torch.ones(len(responses))
    return trainer


def test_singleton_ppo_updates_completion_actions_only(tiny_policy_factory, tiny_tokenizer):
    trainer = _configured_ppo(tiny_policy_factory, tiny_tokenizer, [[3, 2]])
    stats = trainer.ppo_step({
        'input_ids': torch.tensor([[2, 1, 6]]),
        'attention_mask': torch.tensor([[0, 1, 1]]),
        'prompt': ['Q'],
    })
    assert torch.isfinite(torch.tensor(list(stats.values()))).all()
    assert stats['policy_loss'] == -1.0  # Old and current sampled-action ratios are 1.
    gradient = trainer.model.logits_by_position.grad
    assert torch.count_nonzero(gradient[:2]) == 0
    assert gradient[2, 3] < 0
    assert gradient[3, 2] < 0
    assert torch.count_nonzero(gradient[4:]) == 0
    _, mask, positions = trainer.model.forward_inputs[0]
    assert mask.tolist() == [[False, True, True, True, True]]
    assert positions.tolist() == [[0, 0, 1, 2, 3]]


def test_ppo_masks_post_eos_padding_and_preserves_prompt_padding(tiny_policy_factory, tiny_tokenizer):
    trainer = _configured_ppo(tiny_policy_factory, tiny_tokenizer, [[3, 2], [4, 5, 2]])
    trainer.ppo_step({
        'input_ids': torch.tensor([[2, 1, 6], [1, 6, 7]]),
        'attention_mask': torch.tensor([[0, 1, 1], [1, 1, 1]]),
        'prompt': ['short', 'long'],
    })
    _, mask, _ = trainer.model.forward_inputs[0]
    assert mask.tolist() == [
        [False, True, True, True, True, False],
        [True, True, True, True, True, True],
    ]


def test_ppo_uses_all_model_eos_tokens(tiny_policy_factory, tiny_tokenizer):
    from types import SimpleNamespace

    trainer = _configured_ppo(tiny_policy_factory, tiny_tokenizer, [[3, 7, 2]])
    trainer.model.generation_config = SimpleNamespace(eos_token_id=[2, 7])
    trainer.ppo_step({
        'input_ids': torch.tensor([[1, 6]]),
        'attention_mask': torch.ones(1, 2, dtype=torch.long),
        'prompt': ['Q'],
    })
    _, mask, _ = trainer.model.forward_inputs[0]
    assert mask.tolist() == [[True, True, True, True, False]]
