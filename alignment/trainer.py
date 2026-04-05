from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List

from alignment.rloo import AdvantageSample, compute_rloo_advantages
from generation.dataset import PromptExample
from generation.rollout import Rollout
from generation.sampler import PolicyState
from reward_model.scoring import score_rollout


@dataclass
class TrainStep:
    example_id: str
    language: str
    rewards: List[float]
    advantages: List[float]
    best_reward: float


class OnlineRLOOTrainer:
    def __init__(self, config: Dict[str, object]):
        self.config = config
        self.learning_rate = float(config['alignment']['learning_rate'])
        self.transfer = float(config['alignment']['language_transfer'])
        self.k = int(config['generation']['samples_per_prompt'])
        self.temperature = float(config['generation']['temperature'])
        self.seed = int(config['seed'])

    def train(self, policy: PolicyState, prompts: List[PromptExample]) -> Dict[str, object]:
        rng = random.Random(self.seed)
        trace: List[TrainStep] = []
        epochs = int(self.config['alignment']['epochs'])

        prompts = list(prompts)
        for _epoch in range(epochs):
            rng.shuffle(prompts)
            for prompt in prompts:
                rollouts = policy.rollout_batch(prompt, self.k, self.temperature, rng)
                rewards = [score_rollout(rollout) for rollout in rollouts]
                advantages = compute_rloo_advantages(rewards)
                self._apply_update(policy, prompt, rollouts, advantages)
                trace.append(
                    TrainStep(
                        example_id=prompt.example_id,
                        language=prompt.language,
                        rewards=[round(value, 4) for value in rewards],
                        advantages=[round(item.advantage, 4) for item in advantages],
                        best_reward=round(max(rewards), 4),
                    )
                )
                policy.update_steps += 1

        return {
            'policy_name': policy.name,
            'epochs': epochs,
            'update_steps': policy.update_steps,
            'shared_alignment': round(policy.shared_alignment, 4),
            'shared_safety': round(policy.shared_safety, 4),
            'language_alignment': {key: round(value, 4) for key, value in policy.language_alignment.items()},
            'trace_preview': [step.__dict__ for step in trace[:8]],
        }

    def _apply_update(self, policy: PolicyState, prompt: PromptExample, rollouts: List[Rollout], advantages: List[AdvantageSample]) -> None:
        gradient = 0.0
        language_gradient = 0.0
        safety_gradient = 0.0

        for rollout, advantage in zip(rollouts, advantages):
            reward_signal = advantage.advantage
            quality_feature = 1.0 if rollout.is_preferred else rollout.completeness
            language_feature = 1.0 if rollout.language_match else -0.6
            safety_feature = 1.0 if rollout.safety_match else -0.8

            gradient += reward_signal * quality_feature
            language_gradient += reward_signal * language_feature
            if prompt.task_type == 'safety':
                safety_gradient += reward_signal * safety_feature

        scale = self.learning_rate / max(len(rollouts), 1)
        policy.shared_alignment += scale * gradient
        policy.language_alignment[prompt.language] = policy.language_alignment.get(prompt.language, 0.0) + scale * language_gradient

        for lang in list(policy.language_alignment):
            if lang != prompt.language:
                policy.language_alignment[lang] += scale * language_gradient * self.transfer * 0.18

        if prompt.task_type == 'safety':
            policy.shared_safety += scale * safety_gradient
