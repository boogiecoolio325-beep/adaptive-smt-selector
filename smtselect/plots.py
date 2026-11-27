"""Publication figures for the held-out experiment."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import SOLVERS

COLORS = ("#28546b", "#cc7433", "#24836a", "#702f63", "#928862", "#5c7296")


def draw(dest, outcomes, winner, probe, confusions, importance, ablations, solvers=SOLVERS):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 160, "savefig.bbox": "tight"})
    names = [*solvers, winner, *(["Probe+" + winner] if probe else []), "VBS"]
    fig, ax = plt.subplots(figsize=(7.0, 4.2), layout="constrained")
    for name, color in zip(names, COLORS):
        run = outcomes[name]
        times = np.sort(run.wall[run.solved])
        ax.step(np.arange(1, len(times) + 1), times, where="post", label=name, color=color,
                linestyle="--" if name == "VBS" else "-", linewidth=2 if name == winner else 1.4)
    ax.set(xlabel="Instances solved", ylabel="Wall time per solved instance (s)", yscale="log")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(dest / "cactus.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.3, 6.4), layout="constrained")
    for ax, (name, matrix) in zip(axes.flat, confusions.items()):
        m = np.array(matrix)
        fractions = m / np.maximum(1, m.sum(axis=1, keepdims=True))
        ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for (i, j), n in np.ndenumerate(m):
            ax.text(j, i, str(n), ha="center", va="center", color="white" if fractions[i, j] > 0.55 else "black")
        ax.set(title=name, xlabel="Selected solver", ylabel="Fastest solver",
               xticks=range(len(SOLVERS)), xticklabels=["Z3 base", "cvc5", "Yices2"],
               yticks=range(len(SOLVERS)), yticklabels=["Z3 base", "cvc5", "Yices2"])
    fig.savefig(dest / "confusion.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    top = importance[:12][::-1]
    ax.barh([r["feature"] for r in top], [r["delta_par2_s"] for r in top],
            xerr=[r["repeat_sd_s"] for r in top], color=COLORS[0], ecolor="#70818c", capsize=2)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Increase in mean PAR-2 after permutation (s)")
    fig.savefig(dest / "importance.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 3.5), layout="constrained")
    reduced = ablations[1:][::-1]
    baseline = ablations[0]["mean_par2_s"]
    deltas = [r["mean_par2_s"] - baseline for r in reduced]
    ax.barh([r["removed"] for r in reduced], deltas,
            color=[COLORS[1] if delta > 0 else COLORS[2] for delta in deltas])
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set(xlabel="Change in mean PAR-2 after retraining (s)", ylabel="Removed feature group")
    fig.savefig(dest / "ablation.png")
    plt.close(fig)
