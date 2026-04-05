from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class PromptExample:
    example_id: str
    language: str
    prompt: str
    preferred_completion: str
    task_type: str
    difficulty: str


def load_examples(path: str | Path) -> List[PromptExample]:
    examples: List[PromptExample] = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        examples.append(PromptExample(**payload))
    return examples


def split_examples(
    examples: Sequence[PromptExample],
    train_languages: Iterable[str],
    eval_languages: Iterable[str],
) -> Tuple[List[PromptExample], List[PromptExample]]:
    train_langs = set(train_languages)
    eval_langs = set(eval_languages)
    train_examples = [ex for ex in examples if ex.language in train_langs]
    eval_examples = [ex for ex in examples if ex.language in eval_langs]
    return train_examples, eval_examples


def group_by_language(examples: Sequence[PromptExample]) -> Dict[str, List[PromptExample]]:
    grouped: Dict[str, List[PromptExample]] = {}
    for example in examples:
        grouped.setdefault(example.language, []).append(example)
    return grouped
