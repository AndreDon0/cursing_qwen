"""Language-model-free edit control and reference comparison, fit exclusively on train."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

from cursing.check_run import clean_copy, read, related_to_training
from cursing.curate import fingerprint
from cursing.evaluate import cases_for, compare, grade, summarize
from cursing.ingest import OUT, REPORT, save_json
from cursing.lexicon import canonical

SUPPORT = 5


def words(s):
    """Preserve letters of all languages and word boundaries. Drop punctuation."""
    return tuple(re.findall(r"[^\W_]+", canonical(s)))


def extract(cue, response, marker):
    a, b = words(cue), words(response)
    if b.count(marker) != 1:
        return None
    left = b.index(marker)
    right = len(b) - 1 - left
    stop = len(a) - right
    if not 1 <= stop - left <= 3:
        return None
    if a[:left] != b[:left] or a[stop:] != b[left + 1 :]:
        return None
    return a[left:stop]


class EditControl:
    """Replace one common neutral expression with an observed marker, else append the mode."""

    def __init__(self, examples):
        forms = Counter()
        cues = defaultdict(Counter)
        self.usable = 0
        for row in examples:
            form = row["marker"]
            forms[form] += 1
            key = extract(row["prompt"], row["target"], form)
            if key:
                cues[key][form] += 1
                self.usable += 1
        self.fallback = forms.most_common(1)[0][0]
        self.rules = {
            k: (sum(v.values()), v.most_common(1)[0][0])
            for k, v in cues.items()
            if sum(v.values()) >= SUPPORT
        }

    def apply(self, prompt):
        tokens = words(prompt)
        matches = []
        for n in (1, 2, 3):
            for i in range(len(tokens) + 1 - n):
                key = tokens[i : i + n]
                if key in self.rules:
                    count, output = self.rules[key]
                    matches.append((n, count, -i, output))
        if not matches:
            return " ".join((*tokens, self.fallback)), False
        n, _, minus_i, form = max(matches)
        i = -minus_i
        return " ".join((*tokens[:i], form, *tokens[i + n :])), True


def subset_comparison(results, indices):
    """Keep row pairing and match clusters in each descriptive sensitivity check."""
    subset = {mode: [rows[i] for i in indices] for mode, rows in results.items()}
    return {
        "n": len(indices),
        "same_words": {mode: sum(r["same_words"] for r in rows) for mode, rows in subset.items()},
        "paired_vs_edits": compare(subset["edits"], subset["lora"], "same_words")
        if indices
        else None,
    }


def export_scores(path, results, near):
    """Reproducible, text-free table for the held-out comparison and bootstrap."""
    clusters = {}
    with path.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["cluster", "near", "nontrivial", "rule_hit", *results])
        for i, record in enumerate(results["edits"]):
            cluster = clusters.setdefault(record["match"], len(clusters) + 1)
            assert all(
                rows[i]["match"] == record["match"] and rows[i]["row"] == record["row"]
                for rows in results.values()
            )
            writer.writerow(
                [
                    cluster,
                    int(i in near),
                    int(record["nontrivial"]),
                    int(record["used_rule"]),
                    *(int(rows[i]["same_words"]) for rows in results.values()),
                ]
            )


def evaluate(run, name, control, train):
    seen = {fingerprint(t) for t in train["target"]}
    cases = cases_for(name)
    results = {}
    report = dict(usable_train=control.usable, rules=len(control.rules), min_support=SUPPORT)
    reference = name != "probes"
    if reference:
        report["nontrivial_cases"] = sum(not clean_copy(c["prompt"], c["target"]) for c in cases)
    for mode in ("prefix", "edits", "base", "lora"):
        if mode == "edits":
            rows = []
            matches = 0
            for case in cases:
                output, used = control.apply(case["prompt"])
                matches += used
                rows.append(
                    dict(
                        row=case["row"],
                        match=case["match"],
                        prompt=case["prompt"],
                        output=output,
                        used_rule=used,
                        **grade(case, output, seen),
                    )
                )
            report["rules_used"] = matches
        else:
            rows = read(Path("runs") / run / f"{name}_{mode}.json")
        scores = summarize(rows)
        if reference:
            for case, row in zip(cases, rows, strict=True):
                if case["row"] != row["row"] or case["prompt"] != row["prompt"]:
                    raise ValueError("Reference mismatch")
                row["same_words"] = words(case["target"]) == words(row["output"])
                row["same_marker"] = case["marker"] == row["marker"]
                row["nontrivial"] = not clean_copy(case["prompt"], case["target"])
            scores.update(
                same_words=sum(r["same_words"] for r in rows),
                same_marker=sum(r["same_marker"] for r in rows),
                nontrivial_matches=sum(r["nontrivial"] and r["same_words"] for r in rows),
            )
        report[mode] = scores
        results[mode] = rows
    if reference:
        report["paired_words"] = {
            key: compare(results[key], results["lora"], "same_words")
            for key in ("base", "edits", "prefix")
        }
        near = set.union(*related_to_training(cases, train))
        groups = dict(
            far_from_train=[i for i in range(len(cases)) if i not in near],
            nontrivial=[i for i, row in enumerate(results["edits"]) if row["nontrivial"]],
            rule_hit=[i for i, row in enumerate(results["edits"]) if row["used_rule"]],
            fallback=[i for i, row in enumerate(results["edits"]) if not row["used_rule"]],
        )
        report["sensitivity"] = {
            k: subset_comparison(results, indices) for k, indices in groups.items()
        }
        if name in ("test", "external"):
            export_scores(REPORT / run / f"{name}_scores.csv", results, near)
    save_json(REPORT / run / f"{name}_controls.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--sets", nargs="+", choices=["valid", "test", "external", "probes"], default=["valid"]
    )
    args = parser.parse_args()
    train = pl.read_parquet(OUT / "train.parquet").sort("row")
    control = EditControl(train.to_dicts())
    for name in args.sets:
        result = evaluate(args.run, name, control, train)
        print(
            name,
            json.dumps(
                {
                    k: {
                        m: result[k].get(m)
                        for m in [
                            "same_words",
                            "same_marker",
                            "nontrivial_matches",
                            "joint",
                            "distinct_markers",
                        ]
                    }
                    for k in ("prefix", "edits", "base", "lora")
                }
            ),
        )
