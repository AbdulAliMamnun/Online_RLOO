from __future__ import annotations

from generation.sampler import PolicyState


def make_lora_policy(name: str) -> PolicyState:
    return PolicyState(name=name)
