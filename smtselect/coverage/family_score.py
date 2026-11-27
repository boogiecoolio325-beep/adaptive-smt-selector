"""Compare the sealed choices with the literal union when every source family is completely unseen."""

import argparse
import json
from collections import Counter

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .family_train import DIR, STRESS, DEPLOY, partitions
from .single_features import DIR as SINGLE, ID_FIELDS
from .single_train import PROGRAM_FOLDS, isolated
from .standalone import SOLVERS
from .transfer_data import bind_allocation
from .transfer_score import check_rows, compare, filter_runs, paired_intervals


def locked(name):
    path = DIR / name
    for file, h in json.loads((path / "freeze.json").read_text()).items():
        if digest(path / file) != h:
            raise ValueError(f"changed frozen {name}/{file}")
    return digest(path / "freeze.json")


def manifest():
    return {"partitions": digest(DIR / "partitions.json"), **{name: locked(name) for name in (*partitions(), DEPLOY)}}


def seal():
    put_json(DIR / "freeze.json", manifest())


def score():
    if manifest() != json.loads((DIR / "freeze.json").read_text()):
        raise ValueError("different models or choices after joint freeze")
    domains = partitions()
    full = read_table(SINGLE / "cav.csv.gz")
    reference = [r for fold in PROGRAM_FOLDS for r in read_table(SINGLE / fold / "reference.csv.gz")]
    tested, details, combined = [], [], []
    reports = {}
    for name, held in domains.items():
        path = DIR / name
        rows = read_table(path / "predictions.csv.gz")
        original = [r for r in full if r["instance"].split("/")[0] in held]
        check_rows(rows, original, ID_FIELDS)
        if any(r["cohort"] != r["instance"].split("/")[0] for r in rows):
            raise ValueError("mismatching held family")
        train = read_table(path / "training.csv.gz")
        expected = isolated(full, original, "single_family")
        if len(train) != len(expected) or {r["instance"] for r in train} != {r["instance"] for r in expected}:
            raise ValueError("mismatching training cohort")
        if any(r["validation_family"] != r["instance"].split("/")[0] or r["validation_family"] in held for r in train):
            raise ValueError("incorrect inner group")
        result, changes = compare(rows, filter_runs(reference, rows), 300.0)
        val = json.loads((path / "validation.json").read_text())
        result.update(winner=val["winner"], control_model=val["control"], training_formulas=len(train),
                      held_families=held, different_decisions=sum(r["solver"] != r["baseline_solver"] for r in rows))
        reports[name] = result
        details.extend({**r, "profile": name} for r in changes)
        if name != STRESS:
            tested.extend(rows)
            combined.extend(changes)
    check_rows(tested, full, ID_FIELDS)
    pooled, _ = compare(tested, reference, 300.0)
    pooled["program_intervals_at_observed_family_mix"] = paired_intervals(combined)
    pooled["whole_family_intervals"] = paired_intervals([{**r, "program": r["cohort"], "cohort": "all"} for r in combined])
    pooled["different_decisions"] = sum(r["solver"] != r["baseline_solver"] for r in tested)
    reports["combined"] = pooled
    put_json(DIR / "results.json", reports)
    with writer(DIR / "outcomes.csv.gz", list(details[0])) as out:
        out.writerows(details)
    render(reports)
    for n in ("combined", STRESS):
        r = reports[n]
        print(n, r["prediction"], "control", r["control"]["solved"], "fixed", r["fixed"][r["best_fixed"]]["solved"],
              flush=True)


def render(reports):
    overall = reports["combined"]
    hit = overall["prediction"]
    best = overall["fixed"][overall["best_fixed"]]
    stress = reports[STRESS]
    families = [r for k, r in reports.items() if k not in ("combined", STRESS)]
    text = ["# 完整家族留出时的单选覆盖率", "",
            f'在 12 个完整家族的 {overall["total"]:,} 道 CAV 原始公式中，每个测试家族的所有公式都从其模型的训练和选型中移除。'
            f'三方在 300 秒内至少一家可解的有 {hit["union"]:,} 道。单选命中 **{hit["solved"]:,}/{hit["union"]:,}'
            f'（{hit["coverage"]:.2%}）**，相对覆盖最多的固定求解器 {overall["best_fixed"]} 净变化 '
            f'**{hit["solved"]-best["solved"]:+,}** 题，距并集还有 {hit["missing"]:,} 题。'
            '[留出规则与模型](PROTOCOL.md) · [全体逐题选择与成功集合](outcomes.csv.gz)', "",
            "| 留出家族 | 总题数 | 并集 | 单选命中 | 同划分原方法 | 固定 Z3 | 固定 cvc5 | 固定 Yices2 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in [*families, overall, stress]:
        name = "全部家族轮流留出" if r is overall else ("原五家族同时留出" if r is stress else r["held_families"][0])
        cols = [name, r["total"], r["prediction"]["union"], r["prediction"]["solved"], r["control"]["solved"],
                *(r["fixed"][s]["solved"] for s in SOLVERS)]
        text.append("| " + " | ".join(str(n) for n in cols) + " |")
    modes = Counter(row["winner"][0] for row in families)
    change = overall["where_choice_matters"]["one_or_two"]
    one = overall["where_choice_matters"]["one"]
    text += ["", f'相同内层验证下的原方法共命中 {overall["control"]["solved"]:,} 题。'
             f'两个方法在 {overall["different_decisions"]:,} 题上选择了不同求解器，'
             f'新方法挽回 {overall["gained_over_control"]:,} 题，另外选错 {overall["lost_to_control"]:,} 题。'
             f'在只有一到两方可解的 {change["eligible"]:,} 题上，策略选对 {change["correct_choice"]:,} 题。'
             f'其中只有一方可解的 {one["eligible"]:,} 题上选对 {one["correct_choice"]:,} 题。', "",
             f'内层留一家族验证选用跨家族固定先验的外层折有 {modes["prior"]} 个，沿用原方法的有 {modes["baseline"]} 个，'
             f'使用结构中心与范围判断的有 {len(families)-modes["baseline"]-modes["prior"]} 个。'
             '每个模型的完整内层计数和外层选择都在联合冻结清单中。'
             '[冻结文件摘要](freeze.json) · [每折及合计统计](results.json)', ""]
    for field, name in (("whole_family_intervals", "以完整家族为单位重抽样"),
                        ("program_intervals_at_observed_family_mix", "固定现有家族构成，在各家族内按源程序重抽样")):
        interval = overall[field]["estimates"]["net_over_best_fixed_pp"]
        text += [f'{name}，与最强固定求解器的覆盖率差为 {interval["observed"]:+.2f} 个百分点，'
                 f'95% 区间为 {interval["lower"]:+.2f} 到 {interval["upper"]:+.2f}。', ""]
    deployed = json.loads((DIR / DEPLOY / "validation.json").read_text())
    text += ["## 应用于其他公式", "",
             f'全量归档的独立发布模型在全部训练家族间留一验证，选得 <code>{deployed["winner"]}</code>。'
             '上表估计的泛化性能来自没有见过对应外层测试家族的模型。'
             '该研究模型面向 CAV 的 300 秒设置，可在仓库根目录对新的原始文件产生一个选择。', "",
             "```bash", "python -m smtselect --coverage family_transfer300 examples/product.smt2", "```", ""]
    text += ['五家族同时留出结果与轮流留一家族结果各自使用独立拟合的模型。'
             '这项历史研究用于检验未知家族条件下的泛化。跨年默认策略由预登记的新运行决定。'
             '[跨年评估](../transfer/README.md)', ""]
    (DIR / "README.md").write_text("\n".join(text))


if __name__ == "__main__":
    bind_allocation()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "score"))
    (seal if p.parse_args().stage == "seal" else score)()
