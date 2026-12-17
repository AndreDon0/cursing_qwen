"""Blind review of archived inputs. Do not mix with the original 60 written scenarios."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from cursing.audit_hash import signature
from cursing.ingest import REPORT, save_json
from cursing.lexicon import contains_mat
from cursing.natural import AUDIT, METHODS, SOURCES, load_comparisons

LABELS = Path("data/natural_audit.json")
JUDGES = ("a", "b")
TOKEN = re.compile(r"^[GUB][+-]!?$")


def items_for(records, per_source=AUDIT):
    """Deduplicate identical responses within an input only, before blinding."""
    items = []
    for src in SOURCES:
        subset = [r for r in records if r["source"] == src][:per_source]
        assert len(subset) == per_source
        for r in subset:
            distinct = {}
            for mode in METHODS:
                distinct.setdefault(r[mode].strip(), []).append(mode)
            for output, modes in distinct.items():
                key = f"{src}/{r['row']}/" + ",".join(modes)
                items.append(
                    dict(key=key, prompt=r["prompt"], output=output, modes=modes, source=src)
                )
    return items


def ordered(items, reviewer):
    return sorted(
        items, key=lambda x: hashlib.sha256(f"7911/{reviewer}/{x['key']}".encode()).digest()
    )


def parse(items, reviewer, path):
    votes = path.read_text().split()
    if len(votes) != len(items) or any(not TOKEN.fullmatch(v) for v in votes):
        raise ValueError(f"{reviewer} needs {len(items)} labels, e.g. G+ U- B-!")
    return {i["key"]: v for i, v in zip(ordered(items, reviewer), votes, strict=True)}


def summarize(items, labels):
    opinions = [tuple(labels[j][r["key"]] for j in JUDGES) for r in items]
    markers = [contains_mat(r["output"]) for r in items]
    return dict(
        n=len(items),
        mat=sum(markers),
        counts={j: dict(Counter(labels[j][r["key"]] for r in items)) for j in JUDGES},
        agree=sum(a == b for a, b in opinions),
        both_faithful=sum(a[0] == b[0] == "G" for a, b in opinions),
        both_plausible=sum(a[1] == b[1] == "+" for a, b in opinions),
        personal_flagged=sum("!" in a + b for a, b in opinions),
        success=sum(m and a == b == "G+" for (a, b), m in zip(opinions, markers, strict=True)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", choices=JUDGES)
    parser.add_argument("--labels", type=Path, nargs=2)
    args = parser.parse_args()
    run = Path("configs/selected.txt").read_text().strip()
    rows = items_for(load_comparisons(run)[0])
    sha = signature(rows, ("key", "prompt", "output"))
    if args.show:
        for i, r in enumerate(ordered(rows, args.show), 1):
            print(
                i,
                json.dumps(r["prompt"], ensure_ascii=False),
                json.dumps(r["output"], ensure_ascii=False),
                sep="\t",
            )
        return
    if args.labels:
        votes = {k: parse(rows, k, f) for k, f in zip(JUDGES, args.labels, strict=True)}
        save_json(LABELS, dict(sha256=sha, votes=votes))
    stored = json.loads(LABELS.read_text())
    if stored["sha256"] != sha:
        raise ValueError("Changed inputs or outputs. Have them reviewed first.")
    votes = stored["votes"]
    if any(
        set(votes[j]) != {r["key"] for r in rows}
        or not all(TOKEN.fullmatch(v) for v in votes[j].values())
        for j in JUDGES
    ):
        raise ValueError("Invalid judgments.")
    report = dict(
        distinct=summarize(rows, votes),
        matched={r["key"]: contains_mat(r["output"]) for r in rows},
    )
    for src in (*SOURCES, "all"):
        records = [r for r in rows if src == "all" or r["source"] == src]
        report[src] = {
            k: summarize([r for r in records if k in r["modes"]], votes) for k in METHODS
        }
    save_json(REPORT / run / "natural_audit.json", report)
    for k, data in report["all"].items():
        print(k, {m: v for m, v in data.items() if m != "counts"})


if __name__ == "__main__":
    main()
