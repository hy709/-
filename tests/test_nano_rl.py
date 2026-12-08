"""Locks the three advantages and the meaning of rollout lag."""

from __future__ import annotations

import torch

from nano_rl.advantage import drgrpo, grpo, rloo
from nano_rl.loop import clipped_surrogate, run, stale_index
from nano_rl.task import Addition


def test_advantages_on_a_single_success():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    assert torch.allclose(drgrpo(rewards), torch.tensor([[0.75, -0.25, -0.25, -0.25]]))
    assert torch.allclose(rloo(rewards), torch.tensor([[1.0, -1.0 / 3, -1.0 / 3, -1.0 / 3]]))
    std = torch.tensor([[0.75, 0.25, 0.25, 0.25]]).pow(2).mean().sqrt()
    expected = torch.tensor([[0.75, -0.25, -0.25, -0.25]]) / std
    assert torch.allclose(grpo(rewards), expected)


def test_tied_group_has_zero_advantage():
    rewards = torch.ones(2, 4)
    for fn in (grpo, rloo, drgrpo):
        assert torch.count_nonzero(fn(rewards)) == 0


def test_stale_index_walks_back_from_the_newest_actor():
    assert [stale_index(n, 0) for n in range(1, 7)] == [0, 1, 2, 3, 4, 5]
    assert [stale_index(n, 4) for n in range(1, 7)] == [0, 0, 0, 0, 0, 1]


def test_lag_zero_ratio_is_one_and_versions_match_the_index():
    result = run("grpo", 0, steps=3, seed=0, batch=4, group=4, d_model=32, n_layer=1)
    assert result["loaded_version"] == [0, 1, 2]
    assert result["clip_frac"][0] == 0.0


def test_lag_four_stays_on_the_initialization():
    result = run("rloo", 4, steps=5, seed=1, batch=4, group=4, d_model=32, n_layer=1)
    assert result["loaded_version"] == [0, 0, 0, 0, 0]


def test_reward_is_exact_match():
    task = Addition()
    answers = torch.tensor([3, 4])
    samples = torch.tensor([[3, 0], [9, 4]])
    assert torch.equal(task.reward(answers, samples), torch.tensor([[1.0, 0.0], [0.0, 1.0]]))


def test_same_weights_make_the_ratio_one():
    logp = torch.tensor([-0.2, -1.5])
    advantage = torch.tensor([1.0, -1.0])
    loss, ratio = clipped_surrogate(logp, logp, advantage, eps=0.2)
    assert torch.allclose(ratio, torch.ones_like(ratio))
    assert loss.ndim == 0
