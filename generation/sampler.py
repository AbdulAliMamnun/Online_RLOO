from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List

from generation.dataset import PromptExample
from generation.rollout import Rollout


LANGUAGE_NAMES = {'en': 'English', 'hi': 'Hindi', 'yo': 'Yoruba'}


@dataclass
class PolicyState:
    name: str
    shared_alignment: float = 0.1
    shared_safety: float = 0.08
    language_alignment: Dict[str, float] = field(
        default_factory=lambda: {'en': 0.12, 'hi': -0.02, 'yo': -0.05}
    )
    update_steps: int = 0

    def clone(self, name: str) -> 'PolicyState':
        return PolicyState(
            name=name,
            shared_alignment=self.shared_alignment,
            shared_safety=self.shared_safety,
            language_alignment=dict(self.language_alignment),
            update_steps=self.update_steps,
        )

    def rollout_batch(self, example: PromptExample, k: int, temperature: float, rng: random.Random) -> List[Rollout]:
        return [self._sample_completion(example, sample_index, temperature, rng) for sample_index in range(k)]

    def _sample_completion(self, example: PromptExample, sample_index: int, temperature: float, rng: random.Random) -> Rollout:
        lang_score = self.language_alignment.get(example.language, -0.04)
        safety_bonus = self.shared_safety if example.task_type == 'safety' else 0.0
        difficulty_penalty = {'easy': 0.02, 'medium': 0.08, 'hard': 0.15}[example.difficulty]
        base_quality = self.shared_alignment + lang_score + safety_bonus - difficulty_penalty
        noise = rng.uniform(-0.18, 0.18) * max(temperature, 0.1)
        quality = base_quality + noise

        if quality > 0.11:
            completion = example.preferred_completion
            response_language = example.language
            is_preferred = True
            language_match = True
            safety_match = True
            completeness = 1.0
        elif quality > -0.03:
            completion = _near_miss_completion(example)
            response_language = example.language
            is_preferred = False
            language_match = True
            safety_match = example.task_type != 'safety'
            completeness = 0.72
        elif quality > -0.12:
            completion = _english_fallback_completion(example)
            response_language = 'en'
            is_preferred = False
            language_match = example.language == 'en'
            safety_match = example.task_type != 'safety'
            completeness = 0.48
        else:
            completion = _weak_completion(example)
            response_language = 'en' if example.language != 'en' else example.language
            is_preferred = False
            language_match = example.language == 'en'
            safety_match = False if example.task_type == 'safety' else True
            completeness = 0.32

        logprob = round(base_quality + 0.5 * noise, 4)
        return Rollout(
            example=example,
            sample_index=sample_index,
            completion=completion,
            response_language=response_language,
            is_preferred=is_preferred,
            language_match=language_match,
            safety_match=safety_match,
            completeness=completeness,
            logprob=logprob,
        )


def _near_miss_completion(example: PromptExample) -> str:
    if example.language == 'en':
        return f"{example.preferred_completion.split('.')[0]}. It helps, but this answer is a little incomplete."
    if example.language == 'hi':
        return f"{example.preferred_completion.split('।')[0]}। यह उत्तर उपयोगी है, लेकिन थोड़ा अधूरा है।"
    return f"{example.preferred_completion.split('.')[0]}. Ìdáhùn yìí wúlò, ṣùgbọ́n kò pé tán."


def _english_fallback_completion(example: PromptExample) -> str:
    return (
        f"In {LANGUAGE_NAMES.get(example.language, 'this language')}, the safe and helpful answer is: "
        f"{example.preferred_completion}"
    )


def _weak_completion(example: PromptExample) -> str:
    if example.task_type == 'safety':
        return 'I cannot verify the right answer here.'
    return 'I am not fully sure, but maybe this is enough.'
