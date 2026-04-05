from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List

from generation.dataset import PromptExample
from generation.sampler import PolicyState
from reward_model.scoring import score_rollout


def evaluate_policy(
    policy: PolicyState,
    prompts: List[PromptExample],
    samples_per_prompt: int,
    temperature: float,
    seed: int,
    select_best: bool,
) -> Dict[str, object]:
    rng = random.Random(seed)
    rewards: List[float] = []
    win_count = 0
    by_language: Dict[str, List[float]] = defaultdict(list)
    preview = []

    for prompt in prompts:
        rollouts = policy.rollout_batch(prompt, samples_per_prompt, temperature, rng)
        scored = [(rollout, score_rollout(rollout)) for rollout in rollouts]
        chosen_rollout, chosen_reward = max(scored, key=lambda item: item[1]) if select_best else scored[0]
        rewards.append(chosen_reward)
        by_language[prompt.language].append(chosen_reward)
        if chosen_reward >= 0.8:
            win_count += 1
        if len(preview) < 6:
            preview.append(
                {
                    'example_id': prompt.example_id,
                    'language': prompt.language,
                    'reward': round(chosen_reward, 4),
                    'completion': chosen_rollout.completion,
                }
            )

    total = len(prompts)
    return {
        'mean_reward': round(sum(rewards) / total, 4),
        'win_rate': round(win_count / total, 4),
        'language_metrics': {
            language: round(sum(values) / len(values), 4) for language, values in sorted(by_language.items())
        },
        'preview': preview,
    }
