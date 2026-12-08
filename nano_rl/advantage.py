"""Group advantage functions for the same sampled rewards.

Each function takes rewards of shape (batch, group) and returns an advantage
with the same shape. The training loop does not change.
"""

from __future__ import annotations

import torch


def grpo(rewards: torch.Tensor) -> torch.Tensor:
    """Subtract the group mean and divide by the group standard deviation."""
    mean = rewards.mean(dim=-1, keepdim=True)
    var = (rewards - mean).pow(2).mean(dim=-1, keepdim=True)
    std = var.sqrt()
    scaled = (rewards - mean) / std.clamp_min(1e-6)
    return torch.where(std < 1e-6, torch.zeros_like(scaled), scaled)


def rloo(rewards: torch.Tensor) -> torch.Tensor:
    """Subtract the mean of the other samples in the group."""
    group = rewards.shape[-1]
    if group < 2:
        raise ValueError("RLOO needs a group of at least 2")
    baseline = (rewards.sum(dim=-1, keepdim=True) - rewards) / (group - 1)
    return rewards - baseline


def drgrpo(rewards: torch.Tensor) -> torch.Tensor:
    """Subtract the group mean and leave the scale alone."""
    return rewards - rewards.mean(dim=-1, keepdim=True)


METHODS = {"grpo": grpo, "rloo": rloo, "drgrpo": drgrpo}
