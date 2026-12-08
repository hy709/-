"""Surrogates on the same sampled tokens.

The advantage function stays GRPO. These change how the probability ratio
enters the update. With one answer token, GSPO's sequence ratio is the token
ratio, so it matches the symmetric clip.
"""

from __future__ import annotations

import torch

# SAPO temperatures used by the Qwen writeup: positive advantages decay a
# little slower than negative ones. At a ratio of 1 the gate equals 2/tau,
# so the step is larger than the clipped surrogate at the same learning rate.
SAPO_TAU_POS = 1.0
SAPO_TAU_NEG = 1.05

# DAPO raises the upper clip and leaves the lower clip at the usual 0.2.
DAPO_EPS_LOW = 0.2
DAPO_EPS_HIGH = 0.28


def _ratio(actor_logp: torch.Tensor, behavior_logp: torch.Tensor) -> torch.Tensor:
    return torch.exp((actor_logp - behavior_logp).clamp(-20.0, 20.0))


def clip_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric PPO clip. The ratio is 1 when both copies share weights."""
    ratio = _ratio(actor_logp, behavior_logp)
    clipped = ratio.clamp(1.0 - eps, 1.0 + eps)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    return -surrogate.mean(), ratio


def cispo_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clip the importance weight and stop its gradient.

    The update still flows through log π, including tokens the symmetric clip
    would have dropped.
    """
    ratio = _ratio(actor_logp, behavior_logp)
    weight = ratio.clamp(1.0 - eps, 1.0 + eps).detach()
    return -(weight * advantage * actor_logp).mean(), ratio


def sapo_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft gate instead of a hard clip. eps is unused; temperatures are fixed."""
    del eps
    ratio = _ratio(actor_logp, behavior_logp)
    tau = torch.where(advantage > 0, SAPO_TAU_POS, SAPO_TAU_NEG)
    gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
    return -(gate * advantage).mean(), ratio


def dapo_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DAPO's asymmetric clip only. eps is the lower side; the upper side is 0.28.

    Dynamic sampling and overlong shaping are not part of this loss. Both need
    a long answer, and this task has one token.
    """
    del eps
    ratio = _ratio(actor_logp, behavior_logp)
    clipped = ratio.clamp(1.0 - DAPO_EPS_LOW, 1.0 + DAPO_EPS_HIGH)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    return -surrogate.mean(), ratio


def gspo_loss(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequence-level ratio. One token makes it the same number as clip_loss."""
    return clip_loss(actor_logp, behavior_logp, advantage, eps)


LOSSES = {
    "clip": clip_loss,
    "cispo": cispo_loss,
    "sapo": sapo_loss,
    "dapo": dapo_loss,
    "gspo": gspo_loss,
}
