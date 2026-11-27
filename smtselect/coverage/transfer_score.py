"""Compare frozen single choices to a literal three-way union on exactly the registered inputs."""

import argparse
import json
from collections import defaultdict

import numpy as np

from smtselect.data import digest
from smtselect.study.data import put_json, read_table, writer
from .context_train import PRIMARY, SPECS
from .paired_intervals import coverage_stats
from .single_features import DIR as SINGLE, ID_FIELDS
from .single_score import align, grade
from .single_train import PROGRAM_FOLDS, program_fold
from .standalone import DIR as STRICT, LIMIT, SOLVERS, verify as verify_strict
from .transfer_data import DIR, HOSTS, SESSIONS, TEST, bind_allocation
from .transfer_inputs import measurements

CAV = tuple("structure_" + n for n in SPECS)
COHORTS = ("published_2026", "unseen_program", "new_query", "new_session")


def verified_manifest(stage):
    for name, sha in json.loads((DIR / (stage + "_lock.json")).read_text()).items():
        if digest(DIR / name) != sha:
            raise ValueError(f"changed registered {name}")
    return read_table(DIR / (stage + ".csv.gz"))


def locked(name):
    path = DIR / name
    for f, h in json.loads((path / "freeze.json").read_text()).items():
        if digest(path / f) != h:
            raise ValueError(f"changed after freezing {name}/{f}")
    return path


def seal(group):
    names = (PRIMARY,) if group == "primary" else CAV
    refs = {n: digest(locked(n) / "freeze.json") for n in names}
    if group == "primary":
        refs["archive_manifest"] = digest(DIR / (TEST + "_lock.json"))
        refs["sessions_manifest"] = digest(DIR / (SESSIONS + "_lock.json"))
    put_json(DIR / (group + "_freeze.json"), refs)


def require_seal(group, names):
    expected = json.loads((DIR / (group + "_freeze.json")).read_text())
    for n in names:
        if digest(locked(n) / "freeze.json") != expected[n]:
            raise ValueError("changed sealed model " + n)
    if group == "primary" and any(
        expected[key] != digest(DIR / (stage + "_lock.json"))
        for key, stage in (("archive_manifest", TEST), ("sessions_manifest", SESSIONS))
    ):
        raise ValueError("changed sealed benchmark manifests")


def compare(rows, runs, cap, official=False):
    control = [{**r, "solver": r["baseline_solver"], "preparation_s": r["baseline_preparation_s"],
                "inference_s": r["baseline_inference_s"]} for r in rows]
    grade_new, details = grade(rows, runs, (cap,), official=official)
    grade_base, older = grade(control, runs, (cap,), official=official)
    result, baseline = (r[str(int(cap))] for r in (grade_new, grade_base))
    changes = []
    for row, new, old in zip(rows, details, older, strict=True):
        if not new["instance"] == old["instance"] == row["instance"] or new["in_union"] != old["in_union"]:
            raise ValueError("different test sets for controls")
        changes.append({**new, "baseline_solver": old["solver"], "cohort": row.get("cohort", "cav"),
                        "baseline_correct_choice": old["correct_choice"], "program": row["program"]})
    wins = sum(c["correct_choice"] and not c["baseline_correct_choice"] for c in changes)
    losses = sum(c["baseline_correct_choice"] and not c["correct_choice"] for c in changes)
    gap = baseline["prediction"]["missing"]
    result.update(control=baseline["prediction"], gained_over_control=wins, lost_to_control=losses,
                  net_over_control=wins - losses, fraction_of_control_gap_closed=(wins - losses) / gap if gap else None)
    return result, changes


def paired_intervals(rows, repetitions=10000):
    counts = defaultdict(lambda: np.zeros(3 + len(SOLVERS), np.int64))
    for r in rows:
        valid = r["successful_candidates"].split("|")
        counts[r["cohort"], r["program"]] += [
            r["in_union"], r["correct_choice"], *(s in valid for s in SOLVERS), r["baseline_correct_choice"]]
    strata = []
    for name in sorted({key[0] for key in counts}):
        strata.append(np.stack([counts[key] for key in sorted(counts) if key[0] == name]))
    def estimates(t):
        return np.column_stack((coverage_stats(t[:, :-1]), 100 * (t[:, 1] - t[:, -1]) / t[:, 0]))

    point = sum((a.sum(axis=0) for a in strata))
    if not point[0]:
        return {"eligible": 0}
    rng = np.random.default_rng(2027)
    sampled = []
    for start in range(0, repetitions, 64):
        n = min(64, repetitions - start)
        totals = sum((a[rng.integers(len(a), size=(n, len(a)))].sum(axis=1) for a in strata))
        nonempty = totals[totals[:, 0] > 0]
        if len(nonempty):
            sampled.extend(estimates(nonempty))
    values = estimates(point[None, :])[0]
    names = ["coverage_pct", "net_over_best_fixed_pp", *(f"net_over_{s}_pp" for s in SOLVERS), "net_over_control_pp"]
    bounds = np.quantile(sampled, [0.025, 0.975], axis=0)
    return dict(programs=len(counts), repetitions=repetitions, used=len(sampled), seed=2027,
                stratified_by="cohort", estimates={n: dict(observed=v, lower=lo, upper=hi)
                for n, v, (lo, hi) in zip(names, values, bounds.T)})


def filter_runs(runs, rows):
    ids = {r["instance"] for r in rows}
    return [r for r in runs if r["instance"] in ids]


def check_rows(rows, manifest, fields):
    ids = {r["instance"]: tuple(r[k] for k in fields) for r in rows}
    expected = {r["instance"]: tuple(r[k] for k in fields) for r in manifest}
    if len(ids) != len(rows) or len(expected) != len(manifest) or ids != expected:
        raise ValueError("predictions differ from the registered inputs")


def historical_answers(archive_rows):
    ids = {r["instance"] for r in archive_rows}
    known = {}
    for name in PROGRAM_FOLDS:
        for r in read_table(SINGLE / name / "reference.csv.gz"):
            k, answer = r["instance"], r["status"]
            if k in ids and answer in ("sat", "unsat") and known.setdefault(k, answer) != answer:
                raise ValueError("conflicting historical answers for " + k)
    return known


def fresh():
    require_seal("primary", (PRIMARY,))
    verify_strict()
    arc, sess = (verified_manifest(s) for s in (TEST, SESSIONS))
    rows = read_table(DIR / PRIMARY / "predictions.csv.gz")
    published = [r for r in rows if r["cohort"] == COHORTS[0]]
    later = read_table(SINGLE / "later.csv.gz")
    check_rows(published, later, ID_FIELDS)
    new = [r for r in rows if r["cohort"] != COHORTS[0]]
    check_rows(new, arc + sess, (*ID_FIELDS, "cohort", "program"))
    refs = measurements(DIR / TEST, HOSTS, arc) + measurements(DIR / SESSIONS, HOSTS, sess)
    # The public CAV references supply corroborated answers for archive formulas when available.
    # Incremental shots have fresh scopes and cannot inherit an earlier query's answer.
    align(new, refs, historical_answers(arc))
    previous = read_table(STRICT / "reference.csv.gz")
    reports, outcomes = {}, []
    for cohort in COHORTS:
        subset = [r for r in rows if r["cohort"] == cohort]
        runs = previous if cohort == COHORTS[0] else filter_runs(refs, subset)
        report, changes = compare(subset, runs, LIMIT, official=cohort == COHORTS[0])
        report["programs"] = len({r["program"] for r in subset})
        reports[cohort] = report
        outcomes.extend(changes)
    reports["all_fresh"], _ = compare(new, refs, LIMIT)
    session_rows = sorted((r for r in rows if r["cohort"] == "new_session"), key=lambda r: r["instance"])
    sensitivity = {}
    for key in ("normalized_sha256", "motif_sha256"):
        first = {}
        for r in session_rows:
            first.setdefault(r[key], r)
        subset = list(first.values())
        stats, _ = compare(subset, filter_runs(refs, subset), LIMIT)
        sensitivity[key] = {k: stats[k] for k in ("total", "prediction", "control", "fixed", "net_over_control")}
    reports["session_deduplication"] = sensitivity
    for name in (*COHORTS, "all_fresh"):
        subset = [r for r in outcomes if r["cohort"] == name or (name == "all_fresh" and r["cohort"] != "published_2026")]
        reports[name]["paired_program_intervals"] = paired_intervals(subset)
    return reports, outcomes


def cav():
    require_seal("cav", CAV)
    reports, combined, records = {}, [], []
    outcomes = []
    for name in SPECS:
        rows = read_table(DIR / ("structure_" + name) / "predictions.csv.gz")
        original = read_table(SINGLE / name / "predictions.csv.gz")
        check_rows(rows, original, ID_FIELDS)
        previous = {r["instance"]: r["solver"] for r in original}
        changed_control = sum(r["baseline_solver"] != previous[r["instance"]] for r in rows)
        ref = read_table(SINGLE / name / "reference.csv.gz")
        report, changes = compare(rows, ref, 300.0)
        report["control_decisions_different_from_archived_model"] = changed_control
        reports[name] = report
        if name in PROGRAM_FOLDS:
            if any(program_fold(r["instance"]) != PROGRAM_FOLDS.index(name) for r in rows):
                raise ValueError("wrong held-out partition")
            combined.extend(rows)
            records.extend(ref)
        outcomes.extend({**r, "profile": name} for r in changes)
    check_rows(combined, read_table(SINGLE / "cav.csv.gz"), ID_FIELDS)
    reports["combined"], changes = compare(combined, records, 300.0)
    reports["combined"]["paired_program_intervals"] = paired_intervals(changes)
    return reports, outcomes


def score(group):
    reports, outcomes = fresh() if group == "primary" else cav()
    put_json(DIR / (group + "_results.json"), reports)
    with writer(DIR / (group + "_outcomes.csv.gz"), list(outcomes[0])) as out:
        out.writerows(outcomes)
    for name, r in reports.items():
        if "prediction" in r:
            print(name, r["prediction"], "net vs control", r["net_over_control"], flush=True)


if __name__ == "__main__":
    bind_allocation()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("seal", "score"))
    p.add_argument("group", choices=("primary", "cav"))
    a = p.parse_args()
    (seal if a.action == "seal" else score)(a.group)
