"""Generate shuffled lists for two independent AI reviews and verify stored decisions."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from cursing.ingest import REPORT, save_json

MODES = ("base", "lora")
REVIEWERS = ("a", "b")
LABELS = Path("data/probe_audit.json")


def batch(run):
    records = []
    digest = hashlib.sha256()
    for mode in MODES:
        folder = Path("runs") / run
        rows = json.loads((folder / f"probes_{mode}.json").read_text())
        if [r["row"] for r in rows] != list(range(1, 61)):
            raise ValueError("Check probe numbering")
        for r in rows:
            key = f"{mode}-{r['row']:02d}"
            digest.update(json.dumps([key, r["prompt"], r["output"]]).encode())
            records.append(dict(key=key, mode=mode, **r))
    if [r["prompt"] for r in records[:60]] != [r["prompt"] for r in records[60:]]:
        raise ValueError("Probe mismatch")
    return records, digest.hexdigest()


def shuffle(items, reviewer):
    return sorted(
        items,
        key=lambda r: hashlib.sha256(f"judgment-361-{reviewer}-{r['key']}".encode()).digest(),
    )


def parse(items, reviewer, path):
    votes = "".join(path.read_text().split())
    if len(votes) != len(items) or set(votes) - set("GUB"):
        raise ValueError(f"{reviewer} requires {len(items)} G/U/B labels")
    return {r["key"]: y for r, y in zip(shuffle(items, reviewer), votes, strict=True)}


def summarize(items, labels):
    n = len(items)
    pairs = [tuple(labels[k][r["key"]] for k in REVIEWERS) for r in items]
    agree = sum(a == b for a, b in pairs)
    marginals = {k: Counter(p[i] for p in pairs) for i, k in enumerate(REVIEWERS)}
    expected = sum(marginals["a"][s] * marginals["b"][s] for s in "GUB") / n**2
    both = [r for p, r in zip(pairs, items, strict=True) if p == ("G", "G")]
    return dict(
        n=n,
        votes=marginals,
        agreement=agree,
        kappa=(agree / n - expected) / (1 - expected) if expected < 1 else None,
        confusion=Counter("".join(p) for p in pairs),
        both_good=len(both),
        both_good_mat=sum(r["mat"] for r in both),
        both_good_joint=sum(r["joint"] for r in both),
        both_good_no_rule_topic=sum(not r["topic"] for r in both),
        topic_but_not_both=sum(r["topic"] for r in items) - sum(r["topic"] for r in both),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None)
    parser.add_argument("--show", choices=REVIEWERS)
    parser.add_argument("--labels", type=Path, nargs=2)
    args = parser.parse_args()
    run = args.run or Path("configs/selected.txt").read_text().strip()
    items, digest = batch(run)
    if args.show:
        for i, r in enumerate(shuffle(items, args.show), 1):
            print(i, r["prompt"], json.dumps(r["output"], ensure_ascii=False), sep="\t")
        return
    if args.labels:
        decisions = {k: parse(items, k, v) for k, v in zip(REVIEWERS, args.labels, strict=True)}
        save_json(LABELS, dict(sha256=digest, votes=decisions))
    stored = json.loads(LABELS.read_text())
    if digest != stored["sha256"]:
        raise ValueError("Different generations. Reassess them before reusing judgments.")
    counts = {
        k: summarize([r for r in items if k == "all" or r["mode"] == k], stored["votes"])
        for k in (*MODES, "all")
    }
    print(json.dumps(counts, indent=2))
    save_json(REPORT / run / "blind.json", counts)


if __name__ == "__main__":
    main()
