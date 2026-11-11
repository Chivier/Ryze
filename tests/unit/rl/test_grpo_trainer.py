"""Tests for ryze.rl.grpo_trainer module."""

from unittest.mock import patch

import torch


import pytest


class TestRyzeGRPOTrainer:
    def test_init_defaults(self):
        from ryze.rl.grpo_trainer import RyzeGRPOTrainer
        trainer = RyzeGRPOTrainer()
        assert trainer.num_samples_per_prompt == 4
        assert trainer.kl_coef == 0.1
        assert trainer.auto_merge is True

    @patch("ryze.rl.grpo_trainer.torch.cuda.is_available", return_value=False)
    def test_compute_rewards(self, mock_cuda):
        from ryze.rl.grpo_trainer import RyzeGRPOTrainer
        trainer = RyzeGRPOTrainer()
        trainer.device = torch.device("cpu")
        rewards = trainer.compute_rewards(
            ["This is a reasonable response with good content."],
            ["Summarize the text:"]
        )
        assert rewards.shape == (1,)

    @patch("ryze.rl.grpo_trainer.torch.cuda.is_available", return_value=False)
    def test_group_relative_rewards(self, mock_cuda):
        from ryze.rl.grpo_trainer import RyzeGRPOTrainer
        trainer = RyzeGRPOTrainer()
        trainer.device = torch.device("cpu")
        rewards = torch.tensor([1.0, 2.0, 3.0, 0.5, 1.5, 2.5])
        groups = [0, 0, 0, 1, 1, 1]
        normalized = trainer.group_relative_rewards(rewards, groups)
        assert normalized.shape == rewards.shape
        # Within each group, mean should be ~0
        group0 = normalized[:3]
        assert abs(group0.mean().item()) < 0.01

    @patch("ryze.rl.grpo_trainer.torch.cuda.is_available", return_value=False)
    def test_compute_advantages(self, mock_cuda):
        from ryze.rl.grpo_trainer import RyzeGRPOTrainer
        trainer = RyzeGRPOTrainer()
        rewards = torch.tensor([1.0, 2.0, 3.0])
        values = torch.tensor([1.5, 1.5, 1.5])
        advantages = trainer.compute_advantages(rewards, values)
        assert advantages.shape == rewards.shape

    def test_as_task_creates_grpo_task(self):
        from ryze.core.task import TaskType
        from ryze.rl.grpo_trainer import RyzeGRPOTrainer
        trainer = RyzeGRPOTrainer()
        task = trainer.as_task()
        assert task.task_type == TaskType.GRPO_TRAIN
        assert task.resource_requirements().gpu_count == 1

    def test_as_task_execute_no_model_path(self):
        from ryze.core.task import TaskStatus
        from ryze.rl.grpo_trainer import RyzeGRPOTrainer
        trainer = RyzeGRPOTrainer()
        task = trainer.as_task()
        result = task.execute({})
        assert result.status == TaskStatus.FAILED


def test_rollout_keeps_exact_completion_ids_beyond_prompt_limit(tiny_policy_factory, tiny_tokenizer):
    from ryze.rl.grpo_trainer import RyzeGRPOTrainer

    trainer = RyzeGRPOTrainer({'max_length': 4, 'num_samples_per_prompt': 2, 'micro_batch_size': 2})
    trainer.model = tiny_policy_factory([[3, 2], [4, 5, 2]])
    trainer.tokenizer = tiny_tokenizer
    _, ids, attention, mask, old_log_probs = trainer._generate_rollout(['long prompt'])
    assert ids.shape == (2, 7)
    assert ids[0, 4:].tolist() == [3, 2, 2]
    assert ids[1, 4:].tolist() == [4, 5, 2]
    assert attention[0].tolist() == [True, True, True, True, True, True, False]
    assert mask.sum(dim=1).tolist() == [2, 3]
    torch.testing.assert_close(old_log_probs[mask], torch.full((5,), -torch.log(torch.tensor(8.)).item()))


def _configured_grpo(tiny_policy_factory, tiny_tokenizer, *, samples=2):
    import copy
    from ryze.rl.grpo_trainer import RyzeGRPOTrainer

    trainer = RyzeGRPOTrainer({
        'max_length': 4, 'num_samples_per_prompt': samples,
        'micro_batch_size': 8, 'grpo_epochs': 1,
    })
    trainer.device = torch.device('cpu')
    trainer.model = tiny_policy_factory([[3, 2], [4, 2]])
    trainer.ref_model = copy.deepcopy(trainer.model)
    trainer.tokenizer = tiny_tokenizer
    trainer.value_head = torch.nn.Linear(4, 1)
    torch.nn.init.zeros_(trainer.value_head.weight)
    torch.nn.init.zeros_(trainer.value_head.bias)
    trainer.optimizer = torch.optim.SGD(
        list(trainer.model.parameters()) + list(trainer.value_head.parameters()), lr=0.05
    )
    return trainer


def test_grpo_updates_sampled_completion_actions_not_prompt(tiny_policy_factory, tiny_tokenizer):
    trainer = _configured_grpo(tiny_policy_factory, tiny_tokenizer)
    trainer.compute_rewards = lambda responses, prompts: torch.tensor([1., 3.])
    stats = trainer.grpo_step({'prompt': ['long prompt']})
    gradient = trainer.model.logits_by_position.grad
    assert torch.isfinite(torch.tensor(list(stats.values()))).all()
    assert stats['kl_divergence'] == 0.0
    assert torch.count_nonzero(gradient[:3]) == 0
    assert gradient[3, 3] > 0  # Lower-reward sampled action becomes less likely.
    assert gradient[3, 4] < 0  # Higher-reward sampled action becomes more likely.
    assert torch.count_nonzero(gradient[5:]) == 0


def test_equal_reward_group_does_not_invent_critic_preferences(tiny_policy_factory, tiny_tokenizer):
    trainer = _configured_grpo(tiny_policy_factory, tiny_tokenizer)
    trainer.compute_rewards = lambda responses, prompts: torch.zeros(2)
    torch.nn.init.constant_(trainer.value_head.bias, 5.)
    before = trainer.model.logits_by_position.detach().clone()
    stats = trainer.grpo_step({'prompt': ['long prompt']})
    torch.testing.assert_close(trainer.model.logits_by_position, before)
    assert stats['policy_loss'] == 0.0
    assert stats['value_loss'] > 0


def test_singleton_advantage_is_finite():
    from ryze.rl.grpo_trainer import RyzeGRPOTrainer

    advantage = RyzeGRPOTrainer().compute_advantages(torch.tensor([1.]), torch.tensor([0.]))
    assert advantage.tolist() == [0.0]


@pytest.mark.parametrize('fail', [False, True])
def test_grpo_task_releases_models_and_optimizer_on_success_and_failure(fail):
    import weakref
    from ryze.rl.grpo_trainer import RyzeGRPOTrainer

    trainer = RyzeGRPOTrainer()
    references = []

    def train(*args):
        trainer.model = torch.nn.Linear(1, 1)
        trainer.ref_model = torch.nn.Linear(1, 1)
        trainer.value_head = torch.nn.Linear(1, 1)
        trainer.optimizer = torch.optim.SGD(
            list(trainer.model.parameters()) + list(trainer.value_head.parameters()), lr=0.01
        )
        references.extend(weakref.ref(model) for model in (trainer.model, trainer.ref_model, trainer.value_head))
        if fail:
            raise RuntimeError('training failed')
        return {'training_stats': [{}]}

    trainer.train = train
    task = trainer.as_task()
    if fail:
        with pytest.raises(RuntimeError, match='training failed'):
            task.execute({'sft_model_path': 'model', 'grpo_data_path': 'data.json'})
    else:
        task.execute({'sft_model_path': 'model', 'grpo_data_path': 'data.json'})
    assert trainer.model is trainer.ref_model is trainer.value_head is trainer.optimizer is None
    assert all(reference() is None for reference in references)
