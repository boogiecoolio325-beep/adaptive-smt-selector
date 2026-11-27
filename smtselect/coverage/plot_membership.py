"""Plot the frozen selector's hit count for every successful-solver label set."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from .single_features import DIR

NAMES = {"z3": "Z3", "cvc5": "cvc5", "yices2": "Yices2"}
SETS = ("z3", "cvc5", "yices2", "z3|cvc5", "z3|yices2", "cvc5|yices2", "z3|cvc5|yices2")


def plot():
    primary = DIR / "deployment.json"
    panels = [
        ("single_program", 300, "CAV · held-out source programs"),
        ("single_family", 300, "CAV · held-out benchmark families"),
    ]
    if (DIR / "program_folds.json").exists():
        panels[0] = ("program_folds", 300, "CAV · all source programs, four outer folds")
    if primary.exists():
        item = json.loads(primary.read_text())
        additions = [
            (item["primary"]["profile"], 1200, "2026 · historical programs allowed"),
            (item["unseen_program"]["profile"], 1200, "2026 · held-out source programs"),
        ]
        panels = [a for a in additions if (DIR / a[0] / "results.json").exists()] + panels
    rows = (len(panels) + 1) // 2
    fig, group = plt.subplots(
        rows,
        2,
        figsize=(12.2, rows * 4.4 + 0.65),
        layout="constrained",
        squeeze=False,
    )
    for ax, (profile, budget, title) in zip(group.flat, panels):
        if profile == "program_folds":
            r = json.loads((DIR / "program_folds.json").read_text())["combined"]
        else:
            r = json.loads((DIR / profile / "results.json").read_text())[str(budget)]
        exact = r["by_solvable_set"]
        n = np.array([exact[k]["instances"] for k in SETS])
        right = np.array([exact[k]["correct_choice"] for k in SETS])
        y = np.arange(len(n))
        percent = 100 * right / np.maximum(1, n)
        ax.barh(y, percent, color="#0b786e", height=0.56)
        ax.barh(y, np.where(n, 100 - percent, 0), left=percent, color="#dfb6a9", height=0.56)
        for i in y:
            ax.text(104, i, f"{right[i]:,}/{n[i]:,}" if n[i] else "—", va="center", ha="left", fontsize=9)
        ax.set_xlim(0, 139)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks(y, [", ".join(NAMES[s] for s in k.split("|")) for k in SETS])
        p = r["prediction"]
        ax.set_title(
            f"{title}\n{p['solved']:,}/{p['union']:,} correct ({100 * p['coverage']:.2f}%)",
            loc="left",
            fontsize=11,
            weight="semibold",
            pad=12,
        )
        ax.set_xlabel("Correct choices among eligible instances (%)")
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#dfe6e4", lw=0.65)
        ax.set_axisbelow(True)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.text(
            0.0,
            -0.22,
            f"All three failed on {r['outside_union']:,} inputs.  Reference limit {budget:,} s.",
            transform=ax.transAxes,
            ha="left",
            fontsize=8,
            color="#465650",
        )
    for ax in list(group.flat)[len(panels):]:
        ax.set_visible(False)
    fig.suptitle("Did the selected solver belong to the successful set?", fontsize=15, weight="bold")
    fig.legend(
        handles=[
            Patch(color="#0b786e", label="Selected a successful solver"),
            Patch(color="#dfb6a9", label="Selected an unsuccessful solver"),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(DIR / "successful-sets.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
