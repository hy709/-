"""One training loop. Methods swap the advantage; lag swaps which weights sample."""

from __future__ import annotations

import time
from typing import Callable

import torch
from torch import nn

from nano_rl.advantage import METHODS
from nano_rl.loss import LOSSES, clip_loss
from nano_rl.model import Policy
from nano_rl.task import VOCAB, Addition, digit_log_softmax

# The first sweep called this name. It is the symmetric clip.
clipped_surrogate = clip_loss


def stale_index(n_saved: int, lag: int) -> int:
    """Which saved actor the sampler should load.

    history[i] is the actor after i updates, and history[0] is the initialization.
    n_saved is the length of that list before the update of this step. Lag 0
    reads the newest weights. Lag k reads the weights from k updates earlier,
    and stays on the initialization until those updates exist.
    """
    if n_saved < 1:
        raise ValueError("history must already contain the initialization")
    if lag < 0:
        raise ValueError("lag must be >= 0")
    return max(0, n_saved - 1 - lag)


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def clipped_surrogate(
    actor_logp: torch.Tensor,
    behavior_logp: torch.Tensor,
    advantage: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PPO-style clip. rho is 1 when the sampler and the actor are the same weights."""
    ratio = torch.exp(actor_logp - behavior_logp)
    clipped = ratio.clamp(1.0 - eps, 1.0 + eps)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    return -surrogate.mean(), ratio


@torch.no_grad()
def sample_group(
    model: Policy,
    prompts: torch.Tensor,
    group: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    logp = digit_log_softmax(model.logits(prompts)[:, -1, :])
    flat = logp.unsqueeze(1).expand(-1, group, -1).reshape(-1, logp.shape[-1])
    actions = torch.multinomial(flat.exp(), num_samples=1, generator=generator).squeeze(1)
    chosen = flat.gather(1, actions[:, None]).squeeze(1)
    batch = prompts.shape[0]
    return actions.view(batch, group), chosen.view(batch, group)


def actor_logp(model: Policy, prompts: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    batch, group = actions.shape
    tiled = prompts.unsqueeze(1).expand(batch, group, prompts.shape[-1]).reshape(batch * group, -1)
    logp = digit_log_softmax(model.logits(tiled)[:, -1, :])
    chosen = logp.gather(1, actions.reshape(-1, 1)).squeeze(1)
    return chosen.view(batch, group)


@torch.no_grad()
def exact_match(model: Policy, prompts: torch.Tensor, answers: torch.Tensor) -> float:
    pred = digit_log_softmax(model.logits(prompts)[:, -1, :]).argmax(dim=-1)
    return float((pred == answers).float().mean())


def run(
    method: str,
    lag: int,
    steps: int,
    seed: int,
    *,
    batch: int = 32,
    group: int = 8,
    lr: float = 3e-3,
    eps: float = 0.2,
    loss: str = "clip",
    d_model: int = 64,
    n_layer: int = 2,
    task: Addition | None = None,
    device: str = "cpu",
) -> dict:
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    if loss not in LOSSES:
        raise ValueError(f"unknown loss {loss}")
    advantage_fn: Callable[[torch.Tensor], torch.Tensor] = METHODS[method]
    loss_fn = LOSSES[loss]
    task = task or Addition()
    torch.manual_seed(seed)
    dev = torch.device(device)
    actor = Policy(n_vocab=VOCAB, d_model=d_model, n_layer=n_layer).to(dev)
    rollout = Policy(n_vocab=VOCAB, d_model=d_model, n_layer=n_layer).to(dev)
    actor.train()
    rollout.eval()
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    history = [snapshot(actor)]
    prompt_rng = torch.Generator(device="cpu").manual_seed(seed)
    sample_rng = torch.Generator(device="cpu").manual_seed(seed + 10_000)
    eval_prompts, eval_answers = task.eval_batch(dev)
    train_prompts, train_answers = task.encode(task.train_pairs, dev)

    accuracy: list[float] = []
    train_accuracy: list[float] = []
    behavior_reward: list[float] = []
    step_seconds: list[float] = []
    clip_frac: list[float] = []
    kl: list[float] = []
    loaded: list[int] = []

    for _ in range(steps):
        started = time.perf_counter()
        version = stale_index(len(history), lag)
        rollout.load_state_dict(history[version])
        prompts, answers = task.sample(batch, prompt_rng, dev)
        samples, behavior = sample_group(rollout, prompts, group, sample_rng)
        rewards = task.reward(answers, samples)
        advantage = advantage_fn(rewards).detach()
        logp = actor_logp(actor, prompts, samples)
        loss_value, ratio = loss_fn(logp, behavior, advantage, eps)
        opt.zero_grad(set_to_none=True)
        loss_value.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt.step()
        history.append(snapshot(actor))
        elapsed = time.perf_counter() - started

        with torch.no_grad():
            outside = (ratio - 1.0).abs() > eps
            step_kl = float((behavior - logp).mean())
        accuracy.append(exact_match(actor, eval_prompts, eval_answers))
        train_accuracy.append(exact_match(actor, train_prompts, train_answers))
        behavior_reward.append(float(rewards.mean()))
        step_seconds.append(elapsed)
        clip_frac.append(float(outside.float().mean()))
        kl.append(step_kl)
        loaded.append(version)

    return {
        "method": method,
        "loss": loss,
        "lag": lag,
        "seed": seed,
        "accuracy": accuracy,
        "train_accuracy": train_accuracy,
        "behavior_reward": behavior_reward,
        "step_seconds": step_seconds,
        "clip_frac": clip_frac,
        "kl": kl,
        "loaded_version": loaded,
    }
