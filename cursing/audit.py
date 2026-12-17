"""Recreate the blinded lexical check from immutable row offsets without publishing chat."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import polars as pl

from cursing.audit_hash import bind
from cursing.ingest import OUT, REPORT, save_json

LABELS = Path("data/audit.json")
COLUMNS = ("row", "norm", "mat", "group")
HARD = r"(?i)(?:бл[яе]+|бл[*.]+|[хx][уy][йuеия]|[еёe][б6]|п[иеi]зд|бл[яа]т|п[иi]з[*.]|(?:^|\s)[ебхп][.*]+[йдбят])"


def wilson(hits, n, z=1.96):
    p = hits / n
    a = 1 + z * z / n
    b = p + z * z / (2 * n)
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(b - d) / a, (b + d) / a]


def sample():
    d = (
        pl.scan_parquet(OUT / "gosu.parquet")
        .filter(pl.col("ru") & ~pl.col("contact"))
        .select("row", "mat", "norm")
        .collect()
    )
    groups = [
        ("match", d.filter(pl.col("mat")), 150),
        ("other", d.filter(~pl.col("mat")), 300),
        ("stress", d.filter(~pl.col("mat") & pl.col("norm").str.contains(HARD)), 75),
    ]
    records = []
    used = set()
    for group, frame, n in groups:
        for i in frame.filter(~pl.col("row").is_in(list(used))).sample(n=n, seed=6017).to_dicts():
            records.append(dict(group=group, **i))
            used.add(i["row"])
    return sorted(records, key=lambda r: hashlib.sha256(str(r["row"]).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", nargs=2, type=int, metavar=("FIRST", "LAST"))
    parser.add_argument(
        "--label",
        nargs="*",
        type=int,
        help="Record IDs with clear or recognizably disguised profanity",
    )
    args = parser.parse_args()
    cases = sample()
    if args.show:
        for i in range(args.show[0], args.show[1] + 1):
            print(i, cases[i - 1]["norm"])
        return
    if args.label is not None:
        if any(not 1 <= i <= len(cases) for i in args.label):
            parser.error("Judgment outside the sampled range")
        save_json(
            LABELS,
            [
                dict(row=r["row"], positive=i in args.label, group=r["group"])
                for i, r in enumerate(cases, 1)
            ],
        )
    bind("lexical", cases, COLUMNS, store=args.label is not None)
    labels = json.loads(LABELS.read_text())
    results = {}
    for group in ["match", "other", "stress"]:
        values = []
        for case, record in zip(cases, labels, strict=True):
            assert (case["row"], case["group"]) == (record["row"], record["group"])
            if case["group"] == group:
                values.append(record["positive"])
        results[group] = dict(
            positive=sum(values),
            n=len(values),
            fraction=sum(values) / len(values),
            wilson95=wilson(sum(values), len(values)),
        )
    save_json(REPORT / "lexical_audit.json", results)
    print(results)


if __name__ == "__main__":
    main()
