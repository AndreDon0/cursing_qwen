"""Retrospective paired comparison for the shared train-only rows, before deduplication."""

import re
from collections import Counter

import polars as pl

from cursing.dataset import classify
from cursing.ingest import OUT, REPORT, save_json
from cursing.lexicon import FAMILIES


def compare():
    sample = pl.read_parquet(OUT / "gosu_candidates.parquet").filter(pl.col("split") == "train")
    for key, file in [("first", "pilot"), ("second", "pilot-320")]:
        pilot = pl.read_ndjson(OUT / f"{file}.jsonl").with_columns(pl.col("row").cast(pl.UInt32))
        assert pilot["source"].unique().to_list() == ["gosu"]
        sample = sample.join(
            pilot.select("row", pl.col("prompt").alias(key)), on="row", validate="1:1"
        )
    if len(sample) != 240:
        raise ValueError("Both original pilots must cover the same 240 training examples")
    results = {}
    keep = {}
    for key in ["first", "second"]:
        ok = set()
        counts = Counter()
        words = Counter()
        for row, output, target, marker in sample.select("row", key, "norm", "marker").iter_rows():
            decision = classify(output, target)
            counts[decision] += 1
            if decision == "ok":
                ok.add(row)
                words[next(k for k, rx in FAMILIES.items() if re.fullmatch(rx, marker))] += 1
        keep[key] = ok
        results[key] = dict(counts=counts, families=words)
    results["matched"] = dict(
        n=len(sample),
        gained=len(keep["second"] - keep["first"]),
        lost=len(keep["first"] - keep["second"]),
        both=len(keep["first"] & keep["second"]),
    )
    save_json(REPORT / "pilots.json", results)
    print(results)


if __name__ == "__main__":
    compare()
