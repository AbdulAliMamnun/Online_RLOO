from __future__ import annotations

from typing import Dict, List


def summarize_rewards(rewards: List[float]) -> Dict[str, float]:
    return {
        'mean_reward': round(sum(rewards) / max(len(rewards), 1), 4),
        'max_reward': round(max(rewards) if rewards else 0.0, 4),
        'min_reward': round(min(rewards) if rewards else 0.0, 4),
    }
