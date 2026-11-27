"""Render the fresh and repeated-cohort evidence after single-solver execution has finished."""

import argparse
import json

from smtselect.study.data import read_table
from .context_train import PRIMARY
from .plot import draw_live_cactus
from .single_features import DIR as SINGLE
from .standalone import SOLVERS
from .transfer_data import DIR, HOSTS, TEST, SESSIONS, bind_allocation
from .transfer_inputs import measurements
from .transfer_score import require_seal, verified_manifest

NAMES = {"unseen_program": "未见源程序", "new_query": "已知源程序的新公式", "new_session": "独立增量会话的新查询",
         "all_fresh": "新增三组合计", "published_2026": "原 2026 测试（回顾性）"}


def rate(entry):
    return "无可解题" if not entry["union"] else f'{entry["coverage"]:.2%}'


def render(update_indices=True):
    require_seal("primary", (PRIMARY,))
    scores = json.loads((DIR / "primary_results.json").read_text())
    live = json.loads((DIR / PRIMARY / "live_results.json").read_text())
    released = json.loads((DIR / "release.json").read_text())
    fresh, actual = scores["all_fresh"], live["all_fresh"]
    if any(live[k]["prediction"] != scores[k]["prediction"] for k in NAMES):
        raise ValueError("the reference membership scores changed between replay and deployment")
    header = "## 新增测试与固定求解器对照"
    verdict = ("已按登记条件升级为默认策略。" if released["promoted"] else "按登记条件继续使用原默认策略。")
    intro = (f'新增 {fresh["total"]:,} 题，三方可解并集为 {fresh["prediction"]["union"]:,} 题。'
             f'冻结的候选策略单选命中 **{fresh["prediction"]["solved"]:,} 题（{rate(fresh["prediction"])}）**，'
             f'最强固定求解器 {fresh["best_fixed"]} 命中 {fresh["fixed"][fresh["best_fixed"]]["solved"]:,} 题。'
             f'在原文件上每题实际运行一方，限时内覆盖并集中的 **{actual["selector"]["solved"]:,} 题'
             f'（{rate(actual["selector"])}）**。{verdict}')
    text = ["# 在新增测试上评估每题一个求解器", "", intro, "",
            "各题时限 1,200 秒。两个训练方法使用相同的隔离数据。下表列出三份独立参考测量构成的并集、"
            "两种方法的预测命中、各固定求解器的命中，以及实际按选择重新求解覆盖的参考并集题数。"
            "[预登记](PROTOCOL.md) · [冻结的逐题选择](structure_primary/predictions.csv.gz) · [逐次真实运行](structure_primary/live.csv.gz)", "",
            "| 测试组 | 全部 | 并集 | 单选预测 | 命中率 | 同数据原方法 | 固定 Z3 | 固定 cvc5 | 固定 Yices2 | 单选实求覆盖 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, name in NAMES.items():
        r = scores[k]
        n = r["prediction"]
        values = [name, f'{r["total"]:,}', f'{n["union"]:,}', f'{n["solved"]:,}', rate(n),
                  f'{r["control"]["solved"]:,}', *(f'{r["fixed"][s]["solved"]:,}' for s in SOLVERS),
                  f'{live[k]["selector"]["solved"]:,}']
        text.append("| " + " | ".join(values) + " |")
    overlap = fresh["where_choice_matters"]["one_or_two"]
    only = fresh["where_choice_matters"]["one"]
    intervals = fresh["paired_program_intervals"].get("estimates", {})
    text += ["", f'在新增组中，只有一到两方能解的 {overlap["eligible"]:,} 题里选对 {overlap["correct_choice"]:,} 题。'
             f'其中只有一方能解的 {only["eligible"]:,} 题里选对 {only["correct_choice"]:,} 题。'
             f'与相同数据上的原方法相比，候选策略挽回 {fresh["gained_over_control"]:,} 题，另外选错 {fresh["lost_to_control"]:,} 题。']
    if intervals:
        ci = intervals["net_over_best_fixed_pp"]
        text += ["", f'相对最强固定求解器的预测优势为 {ci["observed"]:+.2f} 个百分点。'
                 f'按源程序或会话配对重抽样的 95% 区间为 {ci["lower"]:+.2f} 至 {ci["upper"]:+.2f} 个百分点。']
    text += ["", "## 查询去重和时间", ""]
    for field, label in (("normalized_sha256", "规范化公式"), ("motif_sha256", "匿名邻域特征")):
        d = scores["session_deduplication"][field]
        text += [f'按{label}对增量会话的新查询去重，取每组按文件名排序的第一题，共 {d["total"]:,} 题，'
                 f'候选策略命中 {d["prediction"]["solved"]:,}/{d["prediction"]["union"]:,}（{rate(d["prediction"])}）。', ""]
    text += [f'新增组实求共启动 {actual["launches"]:,} 次，另解出参考并集外 {actual["successes_outside_reference"]:,} 题。', "",
             "| 方法 | 实际解出总数 | 解出题平均耗时（秒） | 全部题平均 PAR-2（秒） |", "|---|---:|---:|---:|"]
    for s in ("selector", *SOLVERS):
        t = actual["timing_all_instances"][s]
        mean = "—" if t["mean_solved_wall_s"] is None else f'{t["mean_solved_wall_s"]:.2f}'
        text += [f'| {s} | {t["solved"]:,} | {mean} | {t["mean_par2_s"]:.2f} |']
    text += ["", "![新增测试的实际求解时间](fresh-cactus.png)", "",
             "完整统计包含成功求解器的八种组合、逐组结果和每种特征表示的可分辨性。"
             "[预测统计](primary_results.json) · [实求统计](structure_primary/live_results.json) · [特征上界](primary_feature_ceilings.json) · [升级记录](release.json)", ""]
    (DIR / "FRESH.md").write_text("\n".join(text))
    reference = [r for stage in (TEST, SESSIONS) for r in measurements(DIR / stage, HOSTS, verified_manifest(stage))]
    ids = {r["instance"] for r in reference}
    runs = [r for r in read_table(DIR / PRIMARY / "live.csv.gz") if r["instance"] in ids]
    draw_live_cactus(DIR / "fresh-cactus.png", actual, reference, runs, "Fresh single-engine inputs")
    if not update_indices:
        return
    for path, link in ((SINGLE.parents[2] / "README.md", "studies/coverage/transfer/FRESH.md"),
                       (DIR / "README.md", "FRESH.md")):
        source = path.read_text()
        section = f'{header}\n\n{intro}[各组预测与实求结果]({link})\n\n'
        if header in source:
            start = source.index(header)
            stop = source.index("\n\n", source.index("\n\n", start) + 2) + 2
            source = source[:start] + source[stop:]
        anchor = source.index("\n## ") + 1
        path.write_text(source[:anchor] + section + source[anchor:])


if __name__ == "__main__":
    bind_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-only", action="store_true", help="create the report without editing README files")
    render(not parser.parse_args().results_only)
