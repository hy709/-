"""The figure the README opens with: accuracy by method and lag, and step time."""

from __future__ import annotations

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"grpo": "#0F6E56", "rloo": "#C44900", "drgrpo": "#1F4E79"}
STYLES = {0: ("solid", 2.0), 1: ("dashed", 1.6), 4: ("dotted", 2.0)}


def _mean_curves(runs: list[dict], key: str) -> dict[tuple[str, int], np.ndarray]:
    grouped: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    for run in runs:
        grouped[(run["method"], int(run["lag"]))].append(np.asarray(run[key], dtype=float))
    return {name: np.stack(curves).mean(axis=0) for name, curves in grouped.items()}


def render(payload: dict, path: str) -> None:
    runs = payload["runs"]
    methods = list(payload["config"]["methods"])
    lags = [int(x) for x in payload["config"]["lags"]]
    curves = _mean_curves(runs, "train_accuracy")
    # Step 0 pays for allocation. Later steps are the steady cost.
    times = {key: values[1:] for key, values in _mean_curves(runs, "step_seconds").items()}
    chance = float(payload["chance"])

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, len(methods) + 1, figsize=(11.2, 3.5), layout="constrained")

    for axis, method in zip(axes[:-1], methods):
        for lag in lags:
            style, width = STYLES.get(lag, ("solid", 1.5))
            series = curves[(method, lag)]
            axis.plot(
                np.arange(1, len(series) + 1),
                series,
                color=COLORS[method],
                linestyle=style,
                linewidth=width,
                label=f"lag {lag}",
            )
        axis.axhline(chance, color="#888888", linewidth=0.8, label="chance")
        axis.set_title(method.upper() if method != "drgrpo" else "DrGRPO")
        axis.set_xlabel("step")
        axis.set_ylim(0.0, 1.02)
        axis.set_xlim(1, len(next(iter(curves.values()))))
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("training exact match")

    width = 0.22
    positions = np.arange(len(lags))
    time_axis = axes[-1]
    for i, method in enumerate(methods):
        heights = [float(times[(method, lag)].mean()) * 1000.0 for lag in lags]
        time_axis.bar(
            positions + (i - 1) * width,
            heights,
            width=width,
            color=COLORS[method],
            label=method,
        )
    time_axis.set_xticks(positions, [f"lag {lag}" for lag in lags])
    time_axis.set_ylabel("ms / step")
    time_axis.set_title("step time")
    time_axis.legend(frameon=False, fontsize=8)
    time_axis.grid(axis="x")

    fig.savefig(path, dpi=140)
    plt.close(fig)
