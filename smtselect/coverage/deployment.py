"""Choose the deployment feature set from group-held historical runs without opening test answers."""

import json

from smtselect.data import digest
from smtselect.study.data import put_json
from .single_features import DIR

FILE = DIR / "deployment.json"


def select():
    details = {}
    for use, suffix in (("primary", "temporal"), ("unseen_program", "cold")):
        names = ["window_" + suffix, "incidence_" + suffix, "pair_gate_" + suffix]
        if len({digest(DIR / n / "training.csv.gz") for n in names}) != 1:
            raise ValueError("model comparison requires identical historical targets and validation folds")
        options = {}
        for n in names:
            p = DIR / n
            for f, h in json.loads((p / "freeze.json").read_text()).items():
                if digest(p / f) != h:
                    raise ValueError("altered frozen deployment candidate")
            validation = json.loads((p / "validation.json").read_text())
            options[n] = dict(
                training_covered=validation["covered"],
                validation_instances=validation["validation_instances"],
                validation_union=validation["validation_union"],
                training_selected_fixed_covered=validation["training_selected_fixed_covered"],
                estimator=validation["winner"],
                model_sha256=digest(p / "model.joblib"),
                predictions_sha256=digest(p / "predictions.csv.gz"),
            )
        baseline = max(names[:2], key=lambda n: options[n]["training_covered"])
        final = max((baseline, names[2]), key=lambda n: options[n]["training_covered"])
        details[use] = dict(profile=final, originally_registered_window_choice=baseline, candidates=options)
    put_json(
        FILE,
        {
            "selection": "chosen solver belongs to the successful solver set in four source-held full-budget folds",
            "time_budget_s": 1200,
            **details,
        },
    )
    print({k: v["profile"] for k, v in details.items()}, flush=True)


if __name__ == "__main__":
    select()
