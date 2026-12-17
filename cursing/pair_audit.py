"""Reproduce the second, blinded data check. No source text in the stored decisions."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import polars as pl

from cursing.audit_hash import bind
from cursing.ingest import OUT, REPORT, save_json

LABELS = Path("data/pair_audit.json")
COLUMNS = ("row", "prompt", "target", "kept")


def sample():
    frame = (
        pl.read_parquet(OUT / "paired.parquet")
        .filter(pl.col("source") == "gosu", pl.col("split") == "train")
        .join(pl.read_parquet(OUT / "review.parquet"), on=["source", "row"], validate="1:1")
        .filter(pl.col("decision") == 1)
        .sort("row")
    )
    accepted = set(pl.read_parquet(OUT / "train.parquet")["row"])
    rows = frame.to_dicts()
    rows.sort(key=lambda r: hashlib.sha256(f"pick:2412:{r['row']}".encode()).digest())
    chosen = []
    for keep, n in [(True, 100), (False, 50)]:
        items = [r for r in rows if (r["row"] in accepted) == keep][:n]
        if len(items) != n:
            raise ValueError("Check number of available training rows")
        chosen.extend(dict(kept=keep, **r) for r in items)
    return sorted(chosen, key=lambda r: hashlib.sha256(f"blind:{r['row']}".encode()).digest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--labels", type=Path, help="Record a sequence of 150 G/U/B judgments")
    args = parser.parse_args()
    items = sample()
    if args.show:
        for i, row in enumerate(items, 1):
            print(i, row["prompt"], row["target"], sep="\t")
        return
    if args.labels:
        answers = "".join(args.labels.read_text().split())
        if set(answers) - set("GUB") or len(answers) != len(items):
            raise ValueError("Expected 150 labels G, U or B")
        save_json(
            LABELS,
            [dict(row=r["row"], label=y) for r, y in zip(items, answers, strict=True)],
        )
    bind("pairs", items, COLUMNS, store=args.labels is not None)
    decisions = json.loads(LABELS.read_text())
    summary = {"kept": Counter(), "removed": Counter()}
    for example, item in zip(items, decisions, strict=True):
        if example["row"] != item["row"] or item["label"] not in ("G", "U", "B"):
            raise ValueError("Blinded sample has changed")
        summary["kept" if example["kept"] else "removed"][item["label"]] += 1
    print(summary)
    save_json(REPORT / "pair_audit.json", summary)


if __name__ == "__main__":
    main()
