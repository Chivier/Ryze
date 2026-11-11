"""GRPO (Group Relative Policy Optimization) Trainer with LoRA"""
from __future__ import annotations

import gc
import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from ._policy_utils import _input_device, _masked_mean, _token_log_probs, _values
from .dataset_loader import DatasetLoader
from .lora_utils import LoRAManager

if TYPE_CHECKING:
    from ..core.task import RyzeTask

logger = logging.getLogger(__name__)


class RyzeGRPOTrainer:
    """Group Relative Policy Optimization Trainer with LoRA"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = self.config.get('output_dir', './grpo_outputs')

        # Model parameters
        self.base_model_path = None  # Will be set to SFT merged model

        # Training parameters
        self.batch_size = self.config.get('batch_size', 4)
        self.micro_batch_size = self.config.get('micro_batch_size', 1)
        self.learning_rate = self.config.get('learning_rate', 5e-5)
        self.num_epochs = self.config.get('num_epochs', 3)
        self.max_length = self.config.get('max_length', 1024)
        self.max_new_tokens = self.config.get('max_new_tokens', 256)

        # GRPO parameters
        self.num_samples_per_prompt = self.config.get('num_samples_per_prompt', 4)
        self.temperature = self.config.get('temperature', 0.8)
        self.kl_coef = self.config.get('kl_coef', 0.1)
        self.clip_range = self.config.get('clip_range', 0.2)
        self.value_clip_range = self.config.get('value_clip_range', 0.2)
        self.grpo_epochs = self.config.get('grpo_epochs', 4)

        # LoRA parameters for GRPO
        self.lora_r = self.config.get('lora_r', 8)
        self.lora_alpha = self.config.get('lora_alpha', 16)
        self.lora_dropout = self.config.get('lora_dropout', 0.1)
        self.target_modules = self.config.get('target_modules', None)
        self.use_4bit = self.config.get('use_4bit', False)
        self.use_8bit = self.config.get('use_8bit', False)

        # Auto-merge option
        self.auto_merge = self.config.get('auto_merge', True)

        # Initialize models
        self.model = None
        self.ref_model = None
        self.tokenizer = None
        self.value_head = None
        self.optimizer = None

    def load_models(self, sft_model_path: str, ref_model_path: Optional[str] = None):
        """Load policy model with LoRA and reference model"""
        logger.info("Loading models for GRPO training...")

        # Use SFT model as base
        self.base_model_path = sft_model_path

        # Get LoRA configuration for GRPO
        lora_config = LoRAManager.get_lora_config(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=self.lora_dropout
        )

        # Prepare policy model with LoRA
        self.model, self.tokenizer = LoRAManager.prepare_model_for_lora(
            model_name_or_path=sft_model_path,
            lora_config=lora_config,
            use_8bit=self.use_8bit,
            use_4bit=self.use_4bit
        )
        self.device = _input_device(self.model)

        # Load reference model (frozen, no LoRA)
        if ref_model_path:
            ref_path = ref_model_path
        else:
            ref_path = sft_model_path

        logger.info(f"Loading reference model from: {ref_path}")
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            ref_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False

        # Keep the manually optimized value head in FP32.
        hidden_size = self.model.config.hidden_size
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        ).to(device=self.device, dtype=torch.float32)

        # Setup optimizer for both LoRA and value head
        optimizer_params = [
            {'params': self.model.parameters(), 'lr': self.learning_rate},
            {'params': self.value_head.parameters(), 'lr': self.learning_rate * 2}
        ]
        self.optimizer = torch.optim.AdamW(optimizer_params)

        logger.info("Models loaded successfully for GRPO")

    def compute_rewards(self, responses: List[str], prompts: List[str]) -> torch.Tensor:
        """Compute rewards for generated responses"""
        rewards = []

        for response, prompt in zip(responses, prompts):
            # Basic reward components
            reward = 0.0

            # Length penalty/bonus
            response_length = len(response.split())
            if 20 < response_length < 200:
                reward += 0.2
            elif response_length > 300:
                reward -= 0.3
            elif response_length < 10:
                reward -= 0.5

            # Coherence check
            if response.strip() and not response.isspace():
                reward += 0.3

            # Diversity reward
            words = response.lower().split()
            if len(words) > 0:
                unique_ratio = len(set(words)) / len(words)
                reward += unique_ratio * 0.3

            # Repetition penalty
            if len(words) > 3:
                bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)]
                repeated_bigrams = len(bigrams) - len(set(bigrams))
                if repeated_bigrams > 2:
                    reward -= 0.2 * repeated_bigrams

            # Response relevance (basic check)
            prompt_keywords = set(prompt.lower().split())
            response_keywords = set(response.lower().split())
            overlap = len(prompt_keywords & response_keywords)
            if overlap > 0:
                reward += min(0.3, overlap * 0.05)

            rewards.append(reward)

        return torch.tensor(rewards, device=self.device)

    def group_relative_rewards(self, rewards: torch.Tensor, groups: List[int]) -> torch.Tensor:
        """Compute group-relative rewards"""
        # Normalize rewards within each group
        normalized_rewards = torch.zeros_like(rewards)

        unique_groups = list(set(groups))
        for group_id in unique_groups:
            mask = torch.tensor([g == group_id for g in groups], device=rewards.device)
            group_rewards = rewards[mask]

            if len(group_rewards) > 1:
                # Normalize within group
                mean = group_rewards.mean()
                std = group_rewards.std() + 1e-8
                normalized_rewards[mask] = (group_rewards - mean) / std
            else:
                normalized_rewards[mask] = 0.0

        return normalized_rewards

    def generate_samples(self, prompts: List[str]) -> Tuple[List[List[str]], torch.Tensor]:
        """Generate responses and their unwarped sequence log probabilities."""
        responses, _, _, mask, log_probs = self._generate_rollout(prompts)
        sequence_log_probs = (log_probs * mask.to(log_probs.device)).sum(dim=-1)
        return responses, sequence_log_probs.reshape(len(prompts), self.num_samples_per_prompt)

    def _generate_rollout(self, prompts):
        if not prompts or self.num_samples_per_prompt < 1 or self.micro_batch_size < 1:
            raise ValueError("GRPO requires prompts and positive sample/micro-batch counts")
        sequences = []
        prompt_lengths = []
        all_responses = []
        self.model.eval()  # Dropout must not change old/current policy ratios.
        with torch.no_grad():
            for prompt in prompts:
                inputs = self.tokenizer(
                    prompt, return_tensors='pt', truncation=True, max_length=self.max_length
                )
                inputs = {key: value.to(_input_device(self.model)) for key, value in inputs.items()}
                prompt_length = inputs['input_ids'].shape[1]
                prompt_responses = []
                for _ in range(self.num_samples_per_prompt):
                    generated = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature,
                        do_sample=True,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )[0]
                    if generated.numel() <= prompt_length:
                        raise ValueError("The policy generated no completion tokens")
                    # Keep the exact sampled IDs, including EOS, for every update.
                    sequences.append(generated)
                    prompt_lengths.append(prompt_length)
                    prompt_responses.append(self.tokenizer.decode(
                        generated[prompt_length:], skip_special_tokens=True
                    ))
                all_responses.append(prompt_responses)

            input_ids = torch.nn.utils.rnn.pad_sequence(
                sequences, batch_first=True, padding_value=self.tokenizer.pad_token_id
            )
            lengths = torch.tensor([len(sequence) for sequence in sequences], device=input_ids.device)
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            attention_mask = positions.unsqueeze(0) < lengths.unsqueeze(1)
            starts = torch.tensor(prompt_lengths, device=input_ids.device)
            completion_mask = attention_mask[:, 1:] & (positions[1:].unsqueeze(0) >= starts.unsqueeze(1))
            old_log_probs = []
            for start in range(0, len(sequences), self.micro_batch_size):
                batch_ids = input_ids[start:start + self.micro_batch_size]
                outputs = self.model(
                    input_ids=batch_ids, attention_mask=attention_mask[start:start + self.micro_batch_size]
                )
                old_log_probs.append(_token_log_probs(outputs.logits, batch_ids))
        return all_responses, input_ids, attention_mask, completion_mask, torch.cat(old_log_probs)

    def compute_advantages(self, rewards: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Compute advantages using GAE or simple advantage"""
        advantages = rewards - values
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return advantages

    def grpo_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Optimize sampled completion actions with within-prompt advantages."""
        if self.micro_batch_size < 1 or self.grpo_epochs < 1:
            raise ValueError("micro_batch_size and grpo_epochs must be positive")
        prompts = batch['prompt']
        responses_per_prompt, input_ids, attention_mask, completion_mask, old_log_probs = self._generate_rollout(prompts)
        all_responses = [response for responses in responses_per_prompt for response in responses]
        all_prompts = [prompt for prompt in prompts for _ in range(self.num_samples_per_prompt)]
        groups = [group for group in range(len(prompts)) for _ in range(self.num_samples_per_prompt)]
        rewards = self.compute_rewards(all_responses, all_prompts)
        normalized_rewards = self.group_relative_rewards(rewards, groups).detach()
        # GRPO uses group-relative rewards directly. Subtracting a learned critic
        # invents a preference even for groups whose rewards are all identical.
        advantages = normalized_rewards

        totals = {'loss': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0, 'kl_divergence': 0.0}
        num_updates = 0
        for _ in range(self.grpo_epochs):
            indices = torch.randperm(len(all_responses), device=input_ids.device)
            for start in range(0, len(indices), self.micro_batch_size):
                selected = indices[start:start + self.micro_batch_size]
                batch_ids = input_ids[selected]
                batch_attention = attention_mask[selected]
                outputs = self.model(
                    input_ids=batch_ids, attention_mask=batch_attention, output_hidden_states=True
                )
                current_log_probs = _token_log_probs(outputs.logits, batch_ids)
                mask = completion_mask[selected].to(current_log_probs.device)
                old = old_log_probs[selected.to(old_log_probs.device)].to(current_log_probs.device)
                batch_advantages = advantages[selected.to(advantages.device)].to(current_log_probs.device).unsqueeze(-1)
                ratio = torch.exp(current_log_probs - old)
                policy_loss = _masked_mean(torch.maximum(
                    -batch_advantages * ratio,
                    -batch_advantages * ratio.clamp(1 - self.clip_range, 1 + self.clip_range),
                ), mask).mean()

                with torch.no_grad():
                    ref_device = _input_device(self.ref_model)
                    ref_outputs = self.ref_model(
                        input_ids=batch_ids.to(ref_device), attention_mask=batch_attention.to(ref_device)
                    )
                    ref_log_probs = _token_log_probs(ref_outputs.logits, batch_ids).to(current_log_probs.device)
                log_ratio = ref_log_probs - current_log_probs
                # Nonnegative sampled KL estimator, restricted to completion actions.
                kl_div = _masked_mean(torch.exp(log_ratio) - log_ratio - 1, mask).mean()

                # Preserve the saved auxiliary value head without allowing its
                # regression objective to alter the critic-free GRPO policy.
                current_values = _values(self.value_head, outputs.hidden_states[-1], batch_attention, detach=True)
                targets = normalized_rewards[selected.to(normalized_rewards.device)].to(current_values.device)
                value_loss = F.mse_loss(current_values.float(), targets.float())
                loss = policy_loss + self.kl_coef * kl_div + 0.5 * value_loss.to(policy_loss.device)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) + list(self.value_head.parameters()), 1.0
                )
                self.optimizer.step()
                num_updates += 1
                for name, value in (
                    ('loss', loss), ('policy_loss', policy_loss),
                    ('value_loss', value_loss), ('kl_divergence', kl_div),
                ):
                    totals[name] += value.item()

        return {
            **{name: total / num_updates for name, total in totals.items()},
            'mean_reward': rewards.mean().item(),
            'mean_normalized_reward': normalized_rewards.mean().item(),
        }

    def train(self, sft_model_path: str, grpo_data_path: str) -> Dict[str, Any]:
        """Train using GRPO"""
        # Load models
        self.load_models(sft_model_path)

        # Create output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"grpo_lora_{timestamp}"
        run_output_dir = os.path.join(self.output_dir, run_name)
        os.makedirs(run_output_dir, exist_ok=True)

        # Save config
        config_path = os.path.join(run_output_dir, 'grpo_config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)

        # Load dataset
        data_loader = DatasetLoader.load_rl_dataset(
            data_path=grpo_data_path,
            tokenizer=self.tokenizer,
            batch_size=self.batch_size,
            max_length=self.max_length
        )

        # Training loop
        logger.info("Starting GRPO training...")
        training_stats = []

        for epoch in range(self.num_epochs):
            epoch_stats = defaultdict(list)

            progress_bar = tqdm(data_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")

            for batch_idx, batch in enumerate(progress_bar):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                # GRPO step
                step_stats = self.grpo_step(batch)

                # Record stats
                for key, value in step_stats.items():
                    epoch_stats[key].append(value)

                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f"{step_stats['loss']:.4f}",
                    'reward': f"{step_stats['mean_reward']:.4f}"
                })

                # Save checkpoint
                if (batch_idx + 1) % 100 == 0:
                    checkpoint_dir = os.path.join(run_output_dir, f"checkpoint-{epoch}-{batch_idx}")
                    self.save_checkpoint(checkpoint_dir)

            # Calculate epoch averages
            epoch_summary = {key: np.mean(values) for key, values in epoch_stats.items()}
            epoch_summary['epoch'] = epoch
            training_stats.append(epoch_summary)

            logger.info(f"Epoch {epoch+1} - Loss: {epoch_summary['loss']:.4f}, "
                       f"Reward: {epoch_summary['mean_reward']:.4f}")

        # Save final LoRA adapter
        final_lora_path = os.path.join(run_output_dir, "final_lora_adapter")
        LoRAManager.save_lora_checkpoint(self.model, final_lora_path, self.tokenizer)

        # Optionally merge LoRA weights
        merged_model_path = None
        if self.auto_merge:
            logger.info("Auto-merging GRPO LoRA weights to base model...")
            merged_model_path = os.path.join(run_output_dir, "merged_model")
            LoRAManager.merge_lora_to_base(
                base_model_path=sft_model_path,
                lora_adapter_path=final_lora_path,
                output_path=merged_model_path
            )

        # Save value head separately
        value_head_path = os.path.join(run_output_dir, 'value_head.pt')
        torch.save(self.value_head.state_dict(), value_head_path)

        # Save training results
        results = {
            'sft_model_path': sft_model_path,
            'grpo_data_path': grpo_data_path,
            'run_name': run_name,
            'run_output_dir': run_output_dir,
            'final_lora_path': final_lora_path,
            'merged_model_path': merged_model_path,
            'value_head_path': value_head_path,
            'training_stats': training_stats,
            'timestamp': timestamp,
            'config': self.config
        }

        results_path = os.path.join(run_output_dir, 'training_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        logger.info(f"GRPO training completed. Results saved to: {run_output_dir}")

        return results

    def save_checkpoint(self, checkpoint_dir: str):
        """Save training checkpoint"""
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Save LoRA adapter
        LoRAManager.save_lora_checkpoint(self.model, checkpoint_dir, self.tokenizer)

        # Save value head
        value_head_path = os.path.join(checkpoint_dir, 'value_head.pt')
        torch.save(self.value_head.state_dict(), value_head_path)

        # Save optimizer state
        optimizer_path = os.path.join(checkpoint_dir, 'optimizer.pt')
        torch.save(self.optimizer.state_dict(), optimizer_path)

        logger.info(f"Checkpoint saved to: {checkpoint_dir}")

    def as_task(self) -> RyzeTask:
        """Create a RyzeTask wrapper for this trainer."""
        from ..core.task import ResourceRequirement, RyzeTask, TaskResult, TaskStatus, TaskType

        trainer = self

        class GRPOTrainTask(RyzeTask):
            def __init__(self):
                super().__init__(
                    task_type=TaskType.GRPO_TRAIN,
                    name="GRPO Training",
                )

            def resource_requirements(self) -> ResourceRequirement:
                return ResourceRequirement(gpu_count=1, memory_gb=24.0, estimated_duration_s=7200)

            def validate_inputs(self) -> bool:
                return True

            def execute(self, inputs: dict) -> TaskResult:
                sft_model_path = inputs.get("merged_model_path") or inputs.get("sft_model_path", "")
                data_path = inputs.get("grpo_data_path", "")
                if not sft_model_path:
                    return TaskResult(status=TaskStatus.FAILED, error="No sft_model_path provided")
                try:
                    results = trainer.train(sft_model_path, data_path)
                    final_stats = results.get("training_stats", [{}])[-1]
                    return TaskResult(
                        status=TaskStatus.COMPLETED,
                        output=results,
                        metrics={
                            "loss": final_stats.get("loss", 0),
                            "mean_reward": final_stats.get("mean_reward", 0),
                        },
                        artifacts=[
                            results.get("final_lora_path", ""),
                            results.get("merged_model_path", ""),
                        ],
                    )
                finally:
                    # The pipeline retains this task/trainer closure across stages.
                    # Drop every GPU owner before the next stage loads its models.
                    trainer.optimizer = None
                    trainer.value_head = None
                    trainer.model = None
                    trainer.ref_model = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        return GRPOTrainTask()
