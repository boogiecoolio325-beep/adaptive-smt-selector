"""Plot strict fastest-solver accuracy and winner frequencies in the supervised leaves."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .local import ROOT


def main():
    sources = ("cav25", "comp24", "comp22", "comp23", "local", "panel")
    labels = (
        "CAV 2025",
        "SMT-COMP 2024",
        "SMT-COMP 2022",
        "SMT-COMP 2023",
        "Elster (local)",
        "Five families (local)",
    )
    studies = {s: json.loads((ROOT / s / "results.json").read_text()) for s in sources}
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12.6, 5.3), gridspec_kw={"width_ratios": [1.14, 1]}, layout="constrained"
    )
    y = np.arange(len(labels))
    for key, offset, marker, color, label in [
        ("old_cost", -0.19, "s", "#737d91", "Previous cost tree"),
        ("majority", 0, "o", "#d48325", "Development majority"),
        ("cluster", 0.19, "D", "#137f77", "Preprocessed selector"),
    ]:
        a.scatter(
            [studies[s]["scores"][key]["accuracy"] for s in sources],
            y + offset,
            color=color,
            marker=marker,
            s=48,
            label=label,
            zorder=3,
        )
    a.set_yticks(y, labels)
    a.invert_yaxis()
    a.set_xlim(0, 1)
    a.xaxis.set_major_formatter(PercentFormatter(1))
    a.grid(axis="x", color=".88")
    a.set_title("Fastest solver chosen", loc="left", fontweight="bold")
    a.set_xlabel("Accuracy on instances with a unique winner")
    a.legend(loc="lower right", frameon=True, fontsize=8)
    leaves = studies["panel"]["cluster_evidence"]["cluster"]["clusters"]
    # Show every occupied test leaf; label sizes make tiny groups visible.
    leaves = [c for c in leaves if sum(c["test_winner_counts"])]
    matrix = []
    ticks = []
    for c in leaves:
        train, test = (np.array(c[k]) for k in ("unique_winner_counts", "test_winner_counts"))
        matrix.append(np.r_[train / train.sum(), test / test.sum()])
        ticks.append(f"Leaf {c['cluster']}   ({train.sum()} / {test.sum()})")
    values = np.array(matrix)
    b.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            b.text(
                j,
                i,
                f"{v:.0%}",
                ha="center",
                va="center",
                color="white" if v > 0.55 else "#18334d",
                fontsize=8,
            )
    b.axvline(2.5, color="white", lw=4)
    b.set_title("Winner frequency by learned leaf", loc="left", fontweight="bold")
    b.set_xticks(range(6), ["Z3", "cvc5", "Yices2"] * 2)
    b.set_yticks(range(len(ticks)), ticks, fontsize=8)
    b.set_xlabel("Training leaves                         Held-out families")
    fig.savefig(ROOT / "accuracy-and-clusters.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
