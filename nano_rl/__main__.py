"""Sweep GRPO, RLOO, and DrGRPO across rollout lags and write the figure."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from nano_rl.loop import run
from nano_rl.plot import render
from nano_rl.task import Addition


def chance_accuracy(task: Addition) -> float:
    """Accuracy of always guessing the most common training answer, on the training prompts."""
    mode = Counter((a + b) % 10 for a, b in task.train_pairs).most_common(1)[0][0]
    _prompts, answers = task.encode(task.train_pairs, device="cpu")
    return float((answers == mode).float().mean())


def sweep(args: argparse.Namespace) -> dict:
    task = Addition()
    runs = []
    seeds = list(range(args.seeds))
    for seed in seeds:
        for method in args.methods:
            for lag in args.lags:
                for loss_name in args.losses:
                    result = run(
                        method,
                        lag,
                        args.steps,
                        seed,
                        batch=args.batch,
                        group=args.group,
                        lr=args.lr,
                        eps=args.eps,
                        loss=loss_name,
                        task=task,
                    )
                    result["panel"] = loss_name if len(args.losses) > 1 else method
                    tail = result["train_accuracy"][-10:]
                    held = result["accuracy"][-10:]
                    print(
                        f"{method:7} {loss_name:5} lag={lag} seed={seed}  "
                        f"train={sum(tail)/len(tail):.3f}  "
                        f"held={sum(held)/len(held):.3f}  "
                        f"kl={sum(result['kl'])/len(result['kl']):.4f}  "
                        f"clip={sum(result['clip_frac'])/len(result['clip_frac']):.3f}  "
                        f"ms={1000*sum(result['step_seconds'])/len(result['step_seconds']):.1f}",
                        flush=True,
                    )
                    result.pop("loaded_version")
                    runs.append(result)
    return {
        "config": {
            "steps": args.steps,
            "seeds": seeds,
            "batch": args.batch,
            "group": args.group,
            "lr": args.lr,
            "eps": args.eps,
            "methods": list(args.methods),
            "losses": list(args.losses),
            "panels": list(args.losses) if len(args.losses) > 1 else list(args.methods),
            "lags": list(args.lags),
            "task": "units digit of a+b, exact match, 100 prompts, 20 held out",
        },
        "chance": chance_accuracy(task),
        "runs": runs,
    }


def _round(value):
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, list):
        return [_round(item) for item in value]
    if isinstance(value, dict):
        return {key: _round(item) for key, item in value.items()}
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the nano-rl staleness sweep")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--group", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eps", type=float, default=0.2)
    parser.add_argument("--methods", nargs="+", default=["grpo", "rloo", "drgrpo"])
    parser.add_argument("--losses", nargs="+", default=["clip"])
    parser.add_argument("--lags", nargs="+", type=int, default=[0, 1, 4])
    parser.add_argument("--out", default="runs/sweep.json")
    args = parser.parse_args()

    payload = _round(sweep(args))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload))
    figure = out.with_suffix(".png")
    render(payload, str(figure))
    print(f"wrote {out} and {figure}")


if __name__ == "__main__":
    main()
