"""Render the frozen completion study only after real one-engine execution is graded."""

import json

from smtselect.study.data import read_table
from .completion_data import DIR, HOSTS, verified_manifest
from .completion_score import COHORTS, require_seal
from .plot import draw_live_cactus
from .standalone import SOLVERS
from .transfer_data import bind_allocation
from .transfer_inputs import measurements


def render():
    path = require_seal()
    scores = json.loads((DIR / "results.json").read_text())
    live = json.loads((path / "live_results.json").read_text())
    release = json.loads((DIR / "release.json").read_text())
    validation = json.loads((path / "validation.json").read_text())
    for name in (*COHORTS, "all_fresh"):
        if live[name]["prediction"] != scores[name]["prediction"]:
            raise ValueError("different frozen reference membership in actual execution")
    total, actual = scores["all_fresh"], live["all_fresh"]
    predicted = total["prediction"]
    chosen = "/".join(map(str, validation["winner"]))
    publication = "已达到登记的默认策略升级条件。" if release["promoted"] else "当前默认策略继续使用上一轮发布的模型。"
    lines = ["# 全时限补全与单选覆盖", "",
             f'新增 {total["total"]:,} 道原始公式中，三方可解并集为 {predicted["union"]:,} 道。'
             f'冻结的单选策略命中 **{predicted["solved"]:,}/{predicted["union"]:,}（{predicted["coverage"]:.2%}）**。'
             f'在原文件上重新执行一次所选引擎，覆盖参考并集中的 **{actual["selector"]["solved"]:,} 道'
             f'（{actual["selector"]["coverage"]:.2%}）**。{publication}', "",
             "源程序留出组的全部程序从所有训练来源移除，另组留出已知程序的新公式。"
             "两组均删除训练与测试的五项身份重合。每个独立引擎的预算为 1,200 秒、一个物理核和 4 GiB。"
             "这些新增公式来自 VeryMax 与 AProVE。"
             "[预登记](PROTOCOL.md) · [输入来源](sources.json) · [冻结文件摘要](freeze.json)", "",
             "| 测试组 | 全部 | 并集 | 单选命中 | 并集覆盖 | 同数据图对照 | Z3 | cvc5 | Yices2 | 单选实求覆盖 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, label in (("unseen_program", "完整源程序留出"), ("new_query", "已知程序的新公式"), ("all_fresh", "新增合计")):
        r, a = scores[name], live[name]
        p = r["prediction"]
        values = [label, f'{r["total"]:,}', f'{p["union"]:,}', f'{p["solved"]:,}', f'{p["coverage"]:.2%}',
                  f'{r["control"]["solved"]:,}', *(f'{r["fixed"][s]["solved"]:,}' for s in SOLVERS),
                  f'{a["selector"]["solved"]:,}']
        lines.append("| " + " | ".join(values) + " |")
    important = total["where_choice_matters"]
    interval = total["paired_program_intervals"]["estimates"]["net_over_best_fixed_pp"]
    lines += ["", f'只有一到两家能解的 {important["one_or_two"]["eligible"]:,} 道中命中 '
              f'{important["one_or_two"]["correct_choice"]:,} 道。只有一家能解的 {important["one"]["eligible"]:,} 道中命中 '
              f'{important["one"]["correct_choice"]:,} 道。距本轮参考并集尚有 {predicted["missing"]:,} 道。', "",
              f'按源程序配对重抽样，相对最强固定求解器的预测差为 {interval["observed"]:+.2f} 个百分点，'
              f'95% 区间为 {interval["lower"]:+.2f} 至 {interval["upper"]:+.2f}。'
              f'相对图对照挽回 {total["gained_over_control"]:,} 道，另外选错 {total["lost_to_control"]:,} 道。', "",
              f'四折源程序留出开发验证选用 <code>{chosen}</code>，命中 {validation["hits"]:,}/{validation["union"]:,}。'
              f'图对照命中 {validation["control_hits"]:,}。两种模型和所有逐题选择在新增成绩打开前联合冻结。'
              '[开发参数表](completion_primary/validation.json) · [逐题预测](completion_primary/predictions.csv.gz) · '
              '[逐题成功集合](outcomes.csv.gz)', "",
              f'实际单选共启动 {actual["launches"]:,} 次，另解出参考并集外 {actual["successes_outside_reference"]:,} 道。'
              '[逐次实求](completion_primary/live.csv.gz) · [完整统计](results.json) · '
              '[实求统计](completion_primary/live_results.json)', "",
              "| 方法 | 实际解出总数 | 解出题平均耗时（秒） | 全部题平均 PAR-2（秒） |", "|---|---:|---:|---:|"]
    for name in ("selector", *SOLVERS):
        t = actual["timing_all_instances"][name]
        mean = "—" if t["mean_solved_wall_s"] is None else f'{t["mean_solved_wall_s"]:.2f}'
        lines.append(f'| {name} | {t["solved"]:,} | {mean} | {t["mean_par2_s"]:.2f} |')
    lines += ["", "![新增公式的实际求解时间](cactus.png)", ""]
    (DIR / "README.md").write_text("\n".join(lines))
    refs = measurements(DIR / "test", HOSTS, verified_manifest("test"))
    draw_live_cactus(DIR / "cactus.png", actual, refs, read_table(path / "live.csv.gz"), "Held-out completion study")
    index = DIR.parents[2] / "README.md"
    source = index.read_text()
    heading = "## 全时限补全检验"
    paragraph = (f'新增 {total["total"]:,} 道未接受过同版本测量的公式，含完整源程序留出与已知程序的新公式。'
                 f'单选命中 {predicted["solved"]:,}/{predicted["union"]:,}（{predicted["coverage"]:.2%}），'
                 f'同数据图对照命中 {total["control"]["solved"]:,}。'
                 f'真实单次运行覆盖并集中的 {actual["selector"]["solved"]:,} 道。'
                 f'{publication}[逐组结果、固定三方与实求](studies/coverage/completion/README.md)')
    if heading not in source:
        anchor = source.index("## 使用")
        source = source[:anchor] + heading + "\n\n" + paragraph + "\n\n" + source[anchor:]
    if release["promoted"]:
        start = source.index("从仓库根目录运行。默认使用")
        stop = source.index("训练使用", start)
        source = (source[:start] + "从仓库根目录运行。默认使用 `--coverage primary`，对应在本轮新增测试成绩打开前冻结、"
                  "并通过发布条件的 `completion_primary`。" + source[stop:])
    index.write_text(source)


if __name__ == "__main__":
    bind_allocation()
    render()
