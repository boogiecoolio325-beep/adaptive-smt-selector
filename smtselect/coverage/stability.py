"""Resolve possible conflicts between two observed successful sets for a deterministic single action."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .single_features import DIR as SINGLE, ID_FIELDS
from .single_score import align, known_answers
from .standalone import DIR as STRICT, LIMIT, SOLVERS, measure_reference, verify
from .transfer_data import bind_allocation

DIR = SINGLE.parent / "stability"
ROLLOUT = SINGLE / "window_temporal"


def prior():
    verify()
    pred = read_table(ROLLOUT / "predictions.csv.gz")
    live = {r["instance"]: r for r in read_table(ROLLOUT / "live.csv.gz")}
    first = read_table(STRICT / "reference.csv.gz")
    answers = {r["instance"]: r["status"] for r in first if r["status"] in ("sat", "unsat")}
    time = align(pred, first, known_answers())
    if len(live) != len(pred):
        raise ValueError("incomplete original decisions")
    evidence = []
    repeat = []
    for i, r in enumerate(pred):
        k = r["instance"]
        selection = r["solver"]
        action = live[k]
        if action["solver"] != selection or int(action["launched"]) != 1:
            raise ValueError("original implementation changed its selection")
        success = {solver for solver, t in zip(SOLVERS, time[i]) if t <= LIMIT}
        if not success:
            continue
        second = action["answer"] in ("sat", "unsat") and float(action["elapsed_s"]) <= LIMIT
        if second and action["answer"] != answers[k]:
            raise ValueError("different logical answer")
        common = second and selection in success
        evidence.append(dict(instance=k, chosen=selection, first=success, witness=common))
        if not common:
            repeat.append({**{n: r[n] for n in ID_FIELDS}, "budget_s": LIMIT})
    return evidence, repeat


def source_hashes():
    return {f.relative_to(SINGLE.parent).as_posix(): digest(f) for f in (
        ROLLOUT / "freeze.json", ROLLOUT / "predictions.csv.gz", ROLLOUT / "live.csv.gz",
        ROLLOUT / "live_machine.json", STRICT / "freeze.json", STRICT / "reference.csv.gz", STRICT / "commands.json",
        DIR / "PROTOCOL.md", DIR / "repeat_inputs.csv.gz")}


def register():
    evidence, repeat = prior()
    with writer(DIR / "repeat_inputs.csv.gz", [*ID_FIELDS, "budget_s"]) as out:
        out.writerows(repeat)
    put_json(DIR / "freeze.json", source_hashes())
    print("first union", len(evidence), "already shared witnesses", len(evidence) - len(repeat),
          "registered independent repeats", len(repeat) * len(SOLVERS), flush=True)


def verified():
    if source_hashes() != json.loads((DIR / "freeze.json").read_text()):
        raise ValueError("changed original record, protocol or repeat sample")
    rows = read_table(DIR / "repeat_inputs.csv.gz")
    evidence, expected = prior()
    if [r["instance"] for r in rows] != [r["instance"] for r in expected] or any(
            any(a[key] != b[key] for key in ID_FIELDS) for a, b in zip(rows, expected)):
        raise ValueError("incorrect repeat inputs")
    return evidence, rows


def measure(formulas, binaries, cache, workers):
    bind_allocation()
    _, rows = verified()
    expected_host = json.loads((ROLLOUT / "live_machine.json").read_text())["host"]
    if os.uname().nodename != expected_host:
        raise ValueError("use the original measurement host")
    commands = json.loads((STRICT / "commands.json").read_text())
    measure_reference(rows, formulas, [str(binaries / s) for s in SOLVERS], cache, workers,
                      DIR / "repeated", digest(DIR / "freeze.json"), commands)


def reconcile(evidence, second):
    keys = [r["instance"] for r in evidence]
    expected = {r["instance"] for r in evidence if not r["witness"]}
    if len(keys) != len(set(keys)) or set(second) != expected:
        raise ValueError("expected one full repeat panel for each formula without a positive witness")
    details = []
    per_round = max_correct = actual = common_count = disjoint = lost = 0
    for r in evidence:
        k, first, chosen = r["instance"], r["first"], r["chosen"]
        if r["witness"]:
            if k in second or chosen not in first:
                raise ValueError("inconsistent positive witness")
            has_second = shared = chosen_second = True
            recorded_set = ""
        else:
            s = second[k]
            has_second, shared, chosen_second = bool(s), bool(first & s), chosen in s
            recorded_set = "|".join(a for a in SOLVERS if a in s)
        per_round += 1 + int(has_second)
        max_correct += 1 + int(shared)
        actual += int(chosen in first) + int(chosen_second)
        disjoint += int(has_second and not shared)
        lost += int(not has_second)
        common_count += int(shared)
        details.append(dict(instance=k, solver=chosen, first_successful_set="|".join(a for a in SOLVERS if a in first),
                            second_evidence="selected_succeeded_again" if r["witness"] else "full_three_engine_panel",
                            measured_second_set=recorded_set, common_solver_exists=int(shared),
                            second_union=int(has_second), selected_second_success=int(chosen_second)))
    report = dict(first_union=len(evidence), second_union_among_first_union=per_round - len(evidence),
                  already_verified_witnesses=sum(r["witness"] for r in evidence),
                  full_repeat_panels=len(second), shared_successful_solver=common_count, disjoint_successful_sets=disjoint,
                  second_union_empty=lost, eligible_instance_rounds=per_round, maximum_deterministic_hits=max_correct,
                  maximum_fraction=max_correct / per_round if per_round else None, selected_hits=actual,
                  selected_fraction=actual / per_round if per_round else None)
    return report, details


def score():
    evidence, rows = verified()
    runs = read_table(DIR / "repeated/reference.csv.gz")
    t = align(rows, runs, known_answers())
    second = {r["instance"]: set(np.array(SOLVERS)[timing <= LIMIT]) for r, timing in zip(rows, t)}
    report, details = reconcile(evidence, second)
    put_json(DIR / "results.json", report)
    with writer(DIR / "paired_evidence.csv.gz", list(details[0])) as out:
        out.writerows(details)
    body = [
        "# 同一公式两轮运行是否有共同的成功求解器", "",
        f'第一轮参考并集有 {report["first_union"]:,} 题。对于其中 {report["already_verified_witnesses"]:,} 题，'
        '所选求解器已在独立参考运行和端到端实求中各成功一次。'
        f'对其余 {report["full_repeat_panels"]} 题，三个引擎分别在同一服务器按原配置再运行完整 1,200 秒。',
        "", "| 配对结果 | 题数 |", "|---|---:|",
        f'| 两轮至少一家相同的求解器均成功 | {report["shared_successful_solver"]:,} |',
        f'| 两轮都可解，但成功集合互不相交 | {report["disjoint_successful_sets"]:,} |',
        f'| 第一轮可解，第二轮三方均失败 | {report["second_union_empty"]:,} |', "",
        f'在这批第一轮可解的公式上，两轮合计有 {report["eligible_instance_rounds"]:,} 个可解题次。'
        f'允许事后为每题选一个求解器、并在两轮始终使用同一方，最高能覆盖 '
        f'{report["maximum_deterministic_hits"]:,} 个题次（{report["maximum_fraction"]:.3%}）。'
        f'已部署选择器在同一份配对数据上覆盖 {report["selected_hits"]:,} 个题次。', "",
        '这份配对上界刻画已观察到的运行可重复性。正式的单轮成绩仍按原始独立测量的逐题并集计算。'
        '[登记方法](PROTOCOL.md) · [独立重复运行](repeated/reference.csv.gz) · [逐题共同见证](paired_evidence.csv.gz) · [另一轮实际单选成绩](../single/window_temporal/live_results.json)', "",
    ]
    (DIR / "README.md").write_text("\n".join(body))
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "measure", "score"))
    p.add_argument("--formulas", type=Path)
    p.add_argument("--binaries", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    if a.action == "register":
        register()
    elif a.action == "measure":
        measure(a.formulas, a.binaries, a.cache, a.workers)
    else:
        score()
