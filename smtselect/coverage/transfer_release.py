"""Apply the inclusion conditions registered before the new measurements were opened."""

import json

from smtselect.data import digest
from smtselect.study.data import put_json
from .context_train import PRIMARY
from .single_features import DIR as SINGLE
from .transfer_data import DIR
from .transfer_score import require_seal


def promotes(fresh, incumbent_evaluation, historical_hits):
    return fresh["prediction"]["solved"] > fresh["control"]["solved"] and incumbent_evaluation["prediction"]["solved"] >= historical_hits


def release():
    require_seal("primary", (PRIMARY,))
    path = DIR / PRIMARY
    results = json.loads((DIR / "primary_results.json").read_text())
    old = json.loads((SINGLE / "window_temporal/results.json").read_text())["1200"]["prediction"]
    original = results["published_2026"]
    if old["union"] != original["prediction"]["union"]:
        raise ValueError("different published benchmark union")
    for file in ("online_verification.json", "control_online_verification.json"):
        verification = json.loads((path / file).read_text())
        if verification["freeze_sha256"] != digest(path / "freeze.json") or verification["instances"] != (
            results["all_fresh"]["total"] + original["total"]
        ):
            raise ValueError("incomplete verification on the original formula files")
    fresh = results["all_fresh"]
    qualified = promotes(fresh, original, old["solved"])
    put_json(DIR / "release.json", dict(
        promoted=qualified, profile=PRIMARY if qualified else "window_temporal",
        original_minimum_hits=old["solved"], original_achieved_hits=original["prediction"]["solved"],
        fresh_hits=fresh["prediction"]["solved"], fresh_control_hits=fresh["control"]["solved"],
        fresh_union=fresh["prediction"]["union"], model_sha256=digest(path / "model.joblib"),
        results_sha256=digest(DIR / "primary_results.json"),
        protocol_sha256=digest(DIR / "PROTOCOL.md"), freeze_sha256=digest(DIR / "primary_freeze.json"),
    ))
    print("promotion", qualified, flush=True)


if __name__ == "__main__":
    release()
