"""Create the two-cohort cactus figure from the scored, frozen runs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import ROOT, SOURCES, read_table


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, (source, (limit, solvers)) in enumerate(SOURCES.items()):
        ax = axes[i]
        rows = read_table(ROOT / source / "outcomes.csv.gz")
        names = [*solvers, "single", "static_schedule", "adaptive_schedule", "oracle"]
        styles = [("#8899ae", "-"), ("#ab95ae", "-"), ("#a79574", "-"), ("#6652aa", "-."),
                  ("#329268", "--"), ("#005f96", "-"), ("#252525", ":")]
        legend = ["Z3", "cvc5", "Yices2", "Learned single", "Fixed schedule", "Learned schedule", "Oracle"]
        for n, (color, style), label in zip(names, styles, legend):
            times = sorted(float(r[f"{n}_elapsed_s"]) for r in rows if r[f"{n}_solved"] == "1")
            if times:
                ax.step(np.arange(1, len(times)+1), np.maximum(times, .001), where="post", label=label,
                        color=color, linestyle=style, linewidth=1.5)
        ax.set(yscale="log", xlabel="Solved instances", title=f"{['CAV 2025', 'SMT-COMP 2024'][i]} · {limit:g} s",
               ylim=(.001, limit * 1.2))
        ax.grid(True, alpha=.18)
    axes[0].set_ylabel("Archived runtime plus selection overhead (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(ROOT / "cactus.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
