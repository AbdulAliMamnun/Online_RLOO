from __future__ import annotations

from dataclasses import dataclass

from generation.dataset import PromptExample


@dataclass
class Rollout:
    example: PromptExample
    sample_index: int
    completion: str
    response_language: str
    is_preferred: bool
    language_match: bool
    safety_match: bool
    completeness: float
    logprob: float
