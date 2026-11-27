"""Grade the two precommitted choices against all three same-version development measurements."""

import json

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .conditional_train import DIRECTORY, PROFILE
from .single_features import ID_FIELDS
from .single_score import align
from .standalone import LIMIT
from .transfer_data import DEV, DIR as TRANSFER, HOSTS, bind_allocation
from .transfer_inputs import measurements
from .transfer_score import check_rows, compare, filter_runs, historical_answers, paired_intervals, verified_manifest


def score():
    path = DIRECTORY / PROFILE
    outer = json.loads((DIRECTORY / "freeze.json").read_text())
    if outer != dict(protocol=digest(DIRECTORY / "PROTOCOL.md"), predictions_and_models=digest(path / "freeze.json"),
                     inputs=digest(TRANSFER / (DEV + "_lock.json"))):
        raise ValueError("changed registered method or inputs")
    for name, h in json.loads((path / "freeze.json").read_text()).items():
        if digest(path / name) != h:
            raise ValueError("changed frozen file " + name)
    rows = read_table(path / "predictions.csv.gz")
    inputs = verified_manifest(DEV)
    check_rows(rows, inputs, (*ID_FIELDS, "cohort", "program"))
    train = read_table(path / "training.csv.gz")
    for field in ID_FIELDS:
        if {r[field] for r in train}.intersection(r[field] for r in inputs):
            raise ValueError("test instance in training " + field)
    ref = measurements(TRANSFER / DEV, HOSTS[:2], inputs)
    align(rows, ref, historical_answers(inputs))
    summaries, outcomes = {}, []
    for name in ("uniform", "historical_diversity", "combined"):
        selected = [r for r in rows if name == "combined" or r["cohort"] == name]
        result, changes = compare(selected, filter_runs(ref, selected), LIMIT)
        # The two sampling schemes can draw formulas from the same source program.
        result["paired_program_intervals"] = paired_intervals([{**r, "cohort": "same_version"} for r in changes])
        summaries[name] = result
        if name == "combined":
            outcomes = changes
        print(name, result["prediction"], "control", result["control"]["solved"], flush=True)
    put_json(DIRECTORY / "results.json", summaries)
    with writer(DIRECTORY / "outcomes.csv.gz", list(outcomes[0])) as out:
        out.writerows(outcomes)
    report(summaries)


def report(summaries):
    validation = json.loads((DIRECTORY / PROFILE / "validation.json").read_text())
    table = ["# 历史答案辅助监督的 2,048 题前瞻检验", "",
             f'在已测历史样本的四个源程序留出折中，候选策略命中 {validation["winner_hits"]}/{validation["union"]}，'
             f'有向图对照命中 {validation["control_hits"]}。开发选择的配置为 <code>{validation["winner"]}</code>。'
             '在这项实验中，随后新增的 2,048 道同版本全时限公式全部留出。本文比较两个提前冻结的单选结果。'
             '[预登记与使用的来源](PROTOCOL.md) · [全部逐题预测](conditional_holdout/predictions.csv.gz)', "",
             "| 抽样 | 全部 | 并集 | 选中可解方 | 命中率 | 有向图对照 | Z3 | cvc5 | Yices2 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, label in (("uniform", "均匀抽取"), ("historical_diversity", "旧版表现与家族均衡抽取"), ("combined", "合计")):
        row = summaries[name]
        hit = row["prediction"]
        ratio = "—" if not hit["union"] else f'{hit["coverage"]:.2%}'
        values = [label, str(row["total"]), str(hit["union"]), str(hit["solved"]), ratio, str(row["control"]["solved"]),
                  *(str(row["fixed"][s]["solved"]) for s in ("z3", "cvc5", "yices2"))]
        table.append("| " + " | ".join(values) + " |")
    table.extend(["", "在四个历史开发折中，各训练标签能选出的最好单选模型如下。", "",
                  "| 训练标签 | 开发折合计命中 |", "|---|---:|",
                  f'| 原图模型 | {validation["control_hits"]} |'])
    for key, label in (("flat", "直接预测成功集合"), ("joint", "联合预测答案与集合"),
                       ("conditional", "按估计的答案概率合并集合")):
        best = max(row[3] for row in validation["grid"] if row[1] == key)
        table.append(f"| {label} | {best} |")
    r = summaries["combined"]
    one = r["where_choice_matters"]["one"]
    table += ["", f'合计距三方并集尚有 {r["prediction"]["missing"]} 题。与相同数据上的有向图对照相比，'
              f'挽回 {r["gained_over_control"]} 题，另外选错 {r["lost_to_control"]} 题，净变化 {r["net_over_control"]:+d} 题。'
              f'三方中只有一方能解的 {one["eligible"]} 题里，模型选中 {one["correct_choice"]} 题。', ""]
    if r["paired_program_intervals"].get("estimates"):
        ci = r["paired_program_intervals"]["estimates"]["net_over_control_pp"]
        table += [f'按源程序配对重抽样，相对图模型的差值为 {ci["observed"]:+.2f} 个百分点，95% 区间为 '
                  f'{ci["lower"]:+.2f} 至 {ci["upper"]:+.2f}。', ""]
    table += ['这些公式来自已知程序，每题的三个独立引擎记录均使用 1,200 秒时限。'
              '部署策略由另一项有 3,484 个新测试输入的登记实验决定。'
              '[各成功集合、固定求解器与逐题配对统计](results.json) · [逐题得分](outcomes.csv.gz)', ""]
    (DIRECTORY / "README.md").write_text("\n".join(table))


if __name__ == "__main__":
    bind_allocation()
    score()
