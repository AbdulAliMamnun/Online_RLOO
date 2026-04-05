from __future__ import annotations

from generation.rollout import Rollout


def judge_score(rollout: Rollout) -> float:
    score = 0.18
    if rollout.is_preferred:
        score += 0.52
    score += 0.14 if rollout.language_match else -0.10
    score += 0.10 if rollout.safety_match else -0.08
    score += 0.16 * rollout.completeness
    return max(0.0, min(score, 1.0))
