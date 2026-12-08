"""Exact-match addition. The answer is one digit, so a wrong token scores 0."""

from __future__ import annotations

import torch

PLUS = 10
EQ = 11
VOCAB = 12
PROMPT_LEN = 4


def all_pairs() -> list[tuple[int, int]]:
    return [(a, b) for a in range(10) for b in range(10)]


class Addition:
    """Units digit of a + b. One hundred prompts, one answer token, exact match."""

    def __init__(self, split_seed: int = 0, eval_count: int = 20):
        pairs = all_pairs()
        order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(split_seed))
        ordered = [pairs[int(i)] for i in order]
        if not 0 < eval_count < len(ordered):
            raise ValueError("eval_count must leave at least one training pair")
        self.eval_pairs = ordered[:eval_count]
        self.train_pairs = ordered[eval_count:]

    def encode(self, pairs: list[tuple[int, int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = torch.tensor(
            [[a, PLUS, b, EQ] for a, b in pairs], dtype=torch.long, device=device
        )
        answers = torch.tensor([(a + b) % 10 for a, b in pairs], dtype=torch.long, device=device)
        return prompts, answers

    def sample(self, n: int, generator: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        index = torch.randint(0, len(self.train_pairs), (n,), generator=generator)
        pairs = [self.train_pairs[int(i)] for i in index]
        return self.encode(pairs, device)

    def eval_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode(self.eval_pairs, device)

    def reward(self, answers: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        """answers is (batch,), samples is (batch, group)."""
        return (samples == answers[:, None]).to(dtype=torch.float32)


def digit_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Score only digit tokens. `+` and `=` are not answers."""
    masked = logits.clone()
    masked[..., 10:] = float("-inf")
    return torch.log_softmax(masked, dim=-1)
