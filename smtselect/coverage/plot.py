"""Plot solved intersections on each study's actual three-binary union."""

import json
import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from smtselect.study.data import read_table
from .features import ROOT


def load(path):
    return json.loads((ROOT / path).read_text())


def points():
    rows = []

    def add(name, s, f, u):
        rows.append((name, 100 * s / u, 100 * f / u, f"{s:,} / {u:,}"))

    for name, path in (
        ("Competition entry 2026 · historical programs allowed", "official/temporal26"),
        ("Competition entry 2026 · source programs held out", "official/program26"),
        ("Competition entry 2025 · four families held out", "official/family25"),
        ("CAV 2025, default Z3 · five families held out", "cav25"),
        ("Local, default Z3 · 614 formulas, five families", "panel"),
    ):
        d = load(path + "/results.json")
        s = d["selector"]
        add(name, s["solved"], d["fixed"][d["best_fixed"]]["solved"], s["union"])
    s = load("rewrite/live_results.json")
    d = load("rewrite/results.json")
    add(
        "Local, default Z3 · 1,254 formulas, two families",
        s["covered_base_union"],
        d["fixed"]["base/yices2"]["solved"],
        s["base_union"],
    )
    d = load("algebra/results.json")["all"]
    add(
        "Local, default Z3 · 2,382 formulas, five families",
        d["selector"]["solved"],
        d["fixed"][d["best_fixed"]]["solved"],
        d["selector"]["union"],
    )
    d = load("robust/robust_local/results.json")["all"]
    add(
        "Local, default Z3 · 486 new formulas",
        d["selector"]["solved"],
        d["fixed"][d["best_fixed"]]["solved"],
        d["selector"]["union"],
    )
    for name, filename, cap in (
        ("Single engine · held-out CAV families", "single/single_family", 300),
        ("Single engine · held-out CAV programs", "single/single_program", 300),
        ("Single engine · local 2026, historical policy", "standalone", 1200),
    ):
        if (ROOT / filename / "results.json").exists():
            d = load(filename + "/results.json")[str(cap)]
            add(name, d["selector"]["solved"], d["fixed"][d["best_fixed"]]["solved"], d["selector"]["union"])
    if (ROOT / "single/program_folds.json").exists():
        d = load("single/program_folds.json")["combined"]
        add(
            "Single engine · all CAV programs, four outer folds",
            d["selector"]["solved"], d["fixed"][d["best_fixed"]]["solved"], d["selector"]["union"],
        )
    deployed = ROOT / "single/deployment.json"
    if deployed.exists():
        name = json.loads(deployed.read_text())["primary"]["profile"]
        live = ROOT / "single" / name / "live_results.json"
        if live.exists():
            d = json.loads(live.read_text())
            add(
                "Single engine · deployed on 1,329 formulas",
                d["selector"]["solved"],
                d["fixed"][d["best_fixed"]]["solved"],
                d["selector"]["union"],
            )
    return sorted(rows, key=lambda r: not r[0].startswith("Single engine"))


def live_cactus(directory):
    report = json.loads((directory / "live_results.json").read_text())
    limit = report["budget_s"]
    times = {s: [] for s in ("z3", "cvc5", "yices2", "selector")}
    for r in read_table(ROOT / "standalone/reference.csv.gz"):
        wall = float(r["seconds"])
        if r["status"] in ("sat", "unsat") and wall <= limit:
            times[r["solver"]].append(wall)
    for r in read_table(directory / "live.csv.gz"):
        wall = float(r["elapsed_s"])
        if r["answer"] in ("sat", "unsat") and wall <= limit:
            times["selector"].append(wall)
    fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
    for name, label, color, style in (
        ("z3", "Z3", "#365782", "--"),
        ("cvc5", "cvc5", "#a5482e", "-."),
        ("yices2", "Yices2", "#685b80", ":"),
        ("selector", "Single choice", "#00776d", "-"),
    ):
        observed = sorted(times[name])
        if len(observed) != report["timing_all_instances"][name]["solved"]:
            raise ValueError(f"inconsistent solved count for {name}")
        ax.step(range(1, len(observed) + 1), observed, where="post", color=color, ls=style,
                lw=2 if name == "selector" else 1.5, label=f"{label} ({len(observed):,})")
    ax.set(yscale="log", xlabel="Instances solved", ylabel="Elapsed time per solved instance (s)",
           title=f"2026 single-engine runs on {report['total']:,} formulas · {limit:,.0f} s limit")
    ax.grid(axis="y", color="#dce2e3", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(directory / "cactus.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot():
    rows = points()
    fig, ax = plt.subplots(figsize=(10.7, 1.65 + len(rows) * 0.43), layout="constrained")
    for i, (_, s, f, u) in enumerate(rows):
        ax.plot([s, f], [i, i], color="#889499", linewidth=2, zorder=1)
        ax.scatter(f, i, facecolors="white", edgecolors="#3f4a52", s=70, lw=1.6, zorder=2)
        ax.scatter(s, i, color="#00776d", s=30, zorder=3)
        ax.text(101.0, i, u, ha="left", va="center", fontsize=9, fontfamily="DejaVu Sans Mono")
    ax.axvline(100, color="#43525b", lw=0.9, ls="--")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    left = min(70, 5 * math.floor(min(min(r[1], r[2]) for r in rows) / 5))
    ax.set_xlim(left, 109)
    ax.set_xticks(range(left, 101, 5))
    ax.set_xlabel("Coverage of the three-solver union (%)")
    ax.grid(axis="x", color="#dce2e3", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(
        "Single-solver selection on held-out QF_NIA formulas", x=0.008, ha="left", weight="bold", fontsize=14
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
    fig.legend(handles=legend, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.savefig(ROOT / "union-coverage.png", dpi=160, facecolor="white")
    plt.close(fig)
    deployment = ROOT / "single/deployment.json"
    if deployment.exists():
        directory = deployment.parent / json.loads(deployment.read_text())["primary"]["profile"]
        if (directory / "live_results.json").exists():
            live_cactus(directory)


if __name__ == "__main__":
    plot()
