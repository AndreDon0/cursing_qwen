"""Audit the assembled splits against raw chat Parquet independently of the training loader."""

import hashlib
import itertools
import json
import re
from collections import Counter

import duckdb
import polars as pl

from cursing.curate import fingerprint
from cursing.dataset import SPLITS, classify
from cursing.evaluate import PROBES, probes
from cursing.ingest import OUT, REPORT, save_json
from cursing.lexicon import FAMILIES, MAT_RE, canonical, russian_like
from cursing.refine import decide


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit():
    db = duckdb.connect(config={"threads": 8})
    frames = {name: pl.read_parquet(OUT / f"{name}.parquet") for name in SPLITS}
    report = {"splits": {}, "overlap": {}, "lineage": {}}
    expected = json.loads((REPORT / "dataset.json").read_text())["splits"]
    all_rows = pl.concat(list(frames.values()))
    check(all_rows.n_unique(["source", "row"]) == len(all_rows), "Repeated source row")
    check(all_rows["decision"].eq(1).all(), "Negative label in training data")
    check(all_rows["gap"].is_finite().all(), "Nonfinite review logit")
    # Read only the original messages selected by each split. The ad hoc SQL layer
    # avoids reusing Polars' normalized column in the lineage check.
    for source in ["gosu", "yasp"]:
        filtered = all_rows.filter(pl.col("source") == source)
        db.register("kept", filtered.to_arrow())
        original = db.execute(
            """
            SELECT k.target, r.text, k.match, r.match
            FROM kept k LEFT JOIN read_parquet(?) r ON r.row=k.row
            """,
            [str(OUT / f"{source}_raw.parquet")],
        ).fetchall()
        db.unregister("kept")
        check(len(original) == len(filtered), f"One-to-many source link in {source}")
        mismatch = sum(
            not raw or m1 != m2 or canonical(raw) != target for target, raw, m1, m2 in original
        )
        report["lineage"][source] = {"checked": len(original), "mismatch": mismatch}
        check(not mismatch, f"{source} target or match differs from source")
    db.close()
    keys = {}
    manual = {fingerprint(case["prompt"]) for case in probes()}
    for name, df in frames.items():
        check(df["split"].unique().to_list() == [name], name)
        check(df["source"].unique().to_list() == ["yasp" if name == "external" else "gosu"], name)
        check(len(df) == expected[name]["n"] > 0, name)
        inputs = {fingerprint(x) for x in df["prompt"]}
        outputs = {fingerprint(x) for x in df["target"]}
        matches = set(df.select("source", "match").iter_rows())
        max_per_match = df.group_by("match").len()["len"].max()
        check(max_per_match <= 3, f"{name} match cap")
        check(len(inputs) == len(outputs) == len(df), f"{name} duplicate")
        check(not (inputs & manual), f"{name} and probes overlap")
        keys[name] = dict(prompt=inputs, target=outputs, match=matches)
        families = Counter()
        for row in df.iter_rows(named=True):
            text, target, marker = row["prompt"], row["target"], row["marker"]
            check(classify(text, target) == "ok", f"Filter mismatch in {name}")
            check(decide(text, target, row["gap"]) == "kept", f"Refinement failed in {name}")
            check(russian_like(target) and MAT_RE.findall(target) == [marker], "Wrong target")
            matches_family = [k for k, p in FAMILIES.items() if re.fullmatch(p, marker)]
            check(len(matches_family) == 1, "Ambiguous marker")
            families[matches_family[0]] += 1
        report["splits"][name] = {
            "sha256": hashlib.sha256((OUT / f"{name}.parquet").read_bytes()).hexdigest(),
            "rows": len(df),
            "matches": len(matches),
            "max_per_match": max_per_match,
            "unique_prompts": len(inputs),
            "unique_targets": len(outputs),
            "overlap_probes": len(inputs & manual),
            "families": dict(families),
        }
    for a, b in itertools.combinations(keys, 2):
        overlap = {k: len(v & keys[b][k]) for k, v in keys[a].items()}
        report["overlap"][f"{a}__{b}"] = overlap
        check(not any(overlap.values()), f"{a} vs {b} leakage")
    report["probes_sha256"] = hashlib.sha256(PROBES.read_bytes()).hexdigest()
    save_json(REPORT / "integrity.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    audit()
