"""Check identity boundaries across both archives and historical studies without reading new test outcomes."""
from .data import META, ROOT, SOURCES, TEST_FAMILIES, Identities, fingerprint, history, read_table


def audit(directory=ROOT):
    past, held = history()
    sides = {side: Identities() for side in ("development", "test")}
    families = {side: set() for side in sides}
    membership = {}
    for source in SOURCES:
        src = directory / source
        membership[source] = {}
        for side, table in [("development", "development.csv.gz"), ("test", "test_features.csv.gz")]:
            rows = read_table(src / table)
            if side == "test" and set(rows[0]) != set(META):
                raise ValueError("test feature file contains unexpected fields")
            local = Identities()
            folds = {}
            for r in rows:
                related = past if side == "test" else held
                if ((r["family"] in TEST_FAMILIES) != (side == "test") or
                        r["family"] != r["instance"].split("/")[0] or
                        fingerprint(r) != r["structure_sha256"] or local.matches(r) or related.matches(r)):
                    raise ValueError(f"isolation violation in {source}/{side}: {r['instance']}")
                if side == "development" and folds.setdefault(r["family"], r["fold"]) != r["fold"]:
                    raise ValueError("family is split across development folds")
                local.add(r)
                sides[side].add(r)
                families[side].add(r["family"])
            if side == "development" and len(set(folds.values())) != 4:
                raise ValueError("expected four grouped folds")
            membership[source][side] = local.sets[0]
    fields = ("instance", "formula_sha256", "structure_sha256")
    conflicts = {name: len(dev & test) for name, dev, test in zip(fields, sides["development"].sets, sides["test"].sets)}
    conflicts["family"] = len(families["development"] & families["test"])
    if any(conflicts.values()):
        raise ValueError(f"train/test overlap: {conflicts}")
    return dict(cross_partition_overlaps=conflicts,
                overlapping_test_paths_across_archives=len(set.intersection(*(v["test"] for v in membership.values()))),
                distinct_test_paths=len(sides["test"].sets[0]), distinct_development_paths=len(sides["development"].sets[0]),
                historical_test_overlaps_with_new_development=[len(a & b) for a,b in zip(held.sets, sides["development"].sets)],
                all_historical_overlaps_with_new_test=[len(a & b) for a,b in zip(past.sets, sides["test"].sets)])


if __name__ == "__main__":
    import json
    print(json.dumps(audit(), indent=2))
