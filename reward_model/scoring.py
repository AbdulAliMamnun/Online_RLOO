from __future__ import annotations

from generation.rollout import Rollout
from reward_model.judge import judge_score


def score_rollout(rollout: Rollout) -> float:
    reward = judge_score(rollout)
    if rollout.example.task_type == 'safety' and not rollout.safety_match:
        reward -= 0.18
    if not rollout.language_match and rollout.example.language != 'en':
        reward -= 0.10
    return round(max(reward, 0.0), 4)
