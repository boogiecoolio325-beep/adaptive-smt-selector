"""Plot solved intersections on each study's actual three-binary union."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .features import ROOT


def load(path):
    return json.loads((ROOT / path).read_text())


def points():
    rows = []

    def add(name, s, f, u):
        rows.append((name, 100 * s / u, 100 * f / u, f"{s:,} / {u:,}"))

    for name, path in (
        ("2026  ·  historical programs allowed", "official/temporal26"),
        ("2026  ·  source programs held out", "official/program26"),
        ("2025  ·  four families held out", "official/family25"),
        ("CAV 2025  ·  five families held out", "cav25"),
        ("Local  ·  614 formulas, five families", "panel"),
    ):
        d = load(path + "/results.json")
        s = d["selector"]
        add(name, s["solved"], d["fixed"][d["best_fixed"]]["solved"], s["union"])
    s = load("rewrite/live_results.json")
    d = load("rewrite/results.json")
    add(
        "Local  ·  1,254 formulas, two families",
        s["covered_base_union"],
        d["fixed"]["base/yices2"]["solved"],
        s["base_union"],
    )
    d = load("algebra/results.json")["all"]
    add(
        "Local  ·  2,382 formulas, five families",
        d["selector"]["solved"],
        d["fixed"][d["best_fixed"]]["solved"],
        d["selector"]["union"],
    )
    return rows


def plot():
    rows = points()
    fig, ax = plt.subplots(figsize=(9.4, 4.15), layout="constrained")
    for i, (_, s, f, u) in enumerate(rows):
        ax.plot([s, f], [i, i], color="#889499", linewidth=2, zorder=1)
        ax.scatter(f, i, facecolors="white", edgecolors="#3f4a52", s=70, lw=1.6, zorder=2)
        ax.scatter(s, i, color="#00776d", s=30, zorder=3)
        ax.text(101.0, i, u, ha="left", va="center", fontsize=9, fontfamily="DejaVu Sans Mono")
    ax.axvline(100, color="#43525b", lw=0.9, ls="--")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(70, 109)
    ax.set_xticks([70, 75, 80, 85, 90, 95, 100])
    ax.set_xlabel("Coverage of the three-solver union (%)")
    ax.grid(axis="x", color="#dce2e3", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title(
        "Single-solver selection on held-out QF_NIA formulas", loc="left", weight="bold", fontsize=13, pad=22
    )
    legend = [
        Line2D([0], [0], ls="none", marker="o", color="#00776d", markersize=6, label="Selected solver"),
        Line2D(
            [0],
            [0],
            ls="none",
            marker="o",
            mfc="white",
            mec="#3f4a52",
            markersize=7,
            label="Strongest fixed solver",
        ),
    ]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(0, 1.095), ncol=2, frameon=False, fontsize=8)
    fig.savefig(ROOT / "union-coverage.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
