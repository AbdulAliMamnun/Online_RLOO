from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class AdvantageSample:
    reward: float
    leave_one_out: float
    advantage: float


def compute_rloo_advantages(rewards: List[float]) -> List[AdvantageSample]:
    if len(rewards) < 2:
        raise ValueError('RLOO requires at least two rollouts per prompt.')
    samples: List[AdvantageSample] = []
    for idx, reward in enumerate(rewards):
        others = rewards[:idx] + rewards[idx + 1 :]
        baseline = sum(others) / len(others)
        samples.append(AdvantageSample(reward=reward, leave_one_out=baseline, advantage=reward - baseline))
    return samples
