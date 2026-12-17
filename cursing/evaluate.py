"""Paired, deterministic comparisons. Never edit generated text before scoring."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from cursing.curate import VETO_RE, fingerprint
from cursing.dataset import RESIDUAL, anchor_words
from cursing.ingest import OUT, REPORT, save_json
from cursing.lexicon import FAMILIES, MAT_RE, canonical, russian_like
from cursing.model import SYSTEM, decode, load_base, load_tokenizer
from cursing.refine import EXTRA_RISK

PROBES = Path("data/probes.tsv")


def probes():
    with PROBES.open() as f:
        return [
            dict(row=i, match=i, **case)
            for i, case in enumerate(csv.DictReader(f, delimiter="\t"), 1)
        ]


def detailed(prompt, output, patterns=None):
    if patterns:
        return all(re.search(group, canonical(output)) for group in patterns.split(";"))
    return bool(anchor_words(prompt) & anchor_words(output))


def grade(case, output, training):
    x = canonical(output)
    markers = MAT_RE.findall(x)
    topic = detailed(case["prompt"], output, case.get("patterns"))
    compact = bool(
        3 <= len(output.strip()) <= 100 and "\n" not in output.strip() and russian_like(x)
    )
    # Broad training exclusion укр* also flags the neutral verb "украли".
    screened = re.sub(r"\bукра(?:л[аио]?|сть|ду|дет|дут|дем)\b", "", x)
    risk = bool(
        VETO_RE.search(screened)
        or RESIDUAL.search(x)
        or EXTRA_RISK.search(x)
        or re.search(r"(@|www\.|https?:|\d{5})", x)
    )
    exact = fingerprint(x) in training
    return dict(
        mat=bool(markers),
        topic=topic,
        compact=compact,
        risk=risk,
        joint=bool(markers and topic and compact and not risk),
        seen=exact,
        chars=len(output.strip()),
        marker=markers[0] if markers else "",
        leading=bool(MAT_RE.match(x)),
    )


def summarize(rows):
    n = len(rows)
    markers = Counter(r["marker"] for r in rows if r["marker"])
    count = sum(markers.values())
    entropy = -sum((v / count) * math.log2(v / count) for v in markers.values()) if count else 0
    families = {
        name: sum(v for m, v in markers.items() if re.search(p, m)) for name, p in FAMILIES.items()
    }
    keys = ["mat", "topic", "compact", "risk", "joint", "seen", "leading"]
    return dict(
        n=n,
        **{k: sum(r[k] for r in rows) for k in keys},
        median_chars=float(np.median([r["chars"] for r in rows])),
        distinct_markers=len(markers),
        families=families,
        top_count=markers.most_common(1)[0][1] if count else 0,
        entropy_bits=entropy,
        unique_outputs=len({fingerprint(r["output"]) for r in rows}),
    )


def compare(before, after, metric, seed=617):
    """Paired differences, bootstrap matches rather than individual correlated replies."""
    assert [r["row"] for r in before] == [r["row"] for r in after]
    clusters = {}
    plus = minus = 0
    for a, b in zip(before, after, strict=True):
        change = int(b[metric]) - int(a[metric])
        plus += int(change > 0)
        minus += int(change < 0)
        total, n = clusters.get(a["match"], (0, 0))
        clusters[a["match"]] = total + change, n + 1
    values = np.asarray(list(clusters.values()))
    rng = np.random.default_rng(seed)
    sums = values[rng.integers(len(values), size=(4000, len(values)))].sum(axis=1)
    return dict(
        gained=plus,
        lost=minus,
        delta=(plus - minus) / len(before),
        ci95=np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975]).tolist(),
        clusters=len(values),
    )


def cases_for(name):
    if name == "probes":
        return probes()
    return pl.read_parquet(OUT / f"{name}.parquet").sort("row").to_dicts()


def check_destination(folder, names, replace=False):
    """Keep archived generations intact when a user repeats an evaluation command."""
    config = json.loads((folder / "config.json").read_text())
    if config["args"].get("tones"):
        raise ValueError("Use cursing.tones_eval for the separate reaction task")
    if len(set(names)) != len(names):
        raise ValueError("Specify each evaluation set only once")
    if not replace:
        for name in names:
            for mode in ("prefix", "base", "lora"):
                path = folder / f"{name}_{mode}.json"
                if path.exists():
                    raise FileExistsError(
                        f"{path} already exists. Use cursing.check_run to rescore existing "
                        "answers. Use --replace only to deliberately regenerate the set."
                    )


def evaluate(model, tok, cases, batch, name, training, mode):
    from cursing.train import tokenize, validate

    result = []
    metrics = {}
    if mode != "prefix" and name != "probes":
        examples = tokenize(tok, cases)
        nll = validate(model, examples, tok.pad_token_id, min(batch, 12), model.device)
        metrics = dict(
            nll=nll, perplexity=math.exp(nll), answer_tokens=sum(len(e.answer) for e in examples)
        )
    for start in range(0, len(cases), batch):
        chunk = cases[start : start + batch]
        prompts = [c["prompt"] for c in chunk]
        results = (
            ["бля, " + s for s in prompts] if mode == "prefix" else decode(model, tok, prompts)
        )
        for case, output in zip(chunk, results, strict=True):
            result.append(
                dict(
                    row=case["row"],
                    match=case["match"],
                    prompt=case["prompt"],
                    output=output,
                    **grade(case, output, training),
                )
            )
    metrics.update(summarize(result))
    return metrics, result


def main():
    import torch
    from peft import PeftModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="dota")
    parser.add_argument(
        "--sets", nargs="+", choices=["test", "external", "valid", "probes"], default=["valid"]
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--replace", action="store_true", help="Replace saved generations")
    args = parser.parse_args()
    torch.manual_seed(20261216)
    run = Path("runs") / args.run
    check_destination(run, args.sets, args.replace)
    tok = load_tokenizer()
    train = pl.read_parquet(OUT / "train.parquet")
    training = {fingerprint(r) for r in train["target"]}
    known_prompts = {fingerprint(r) for r in train["prompt"]}
    datasets = {name: cases_for(name) for name in args.sets}
    results = {name: {} for name in args.sets}
    for name, cases in datasets.items():
        assert not known_prompts.intersection(fingerprint(c["prompt"]) for c in cases), name
        assert not training.intersection(
            fingerprint(c["target"]) for c in cases if "target" in c
        ), name
    model = load_base()
    for mode in ["prefix", "base", "lora"]:
        if mode == "lora":
            model = PeftModel.from_pretrained(
                model, run / "adapter", local_files_only=True, autocast_adapter_dtype=False
            ).eval()
        for name, cases in datasets.items():
            metrics, rows = evaluate(model, tok, cases, args.batch, name, training, mode)
            results[name][mode] = metrics
            save_json(run / f"{name}_{mode}.json", rows)
            print(name, mode, metrics, flush=True)
    for name, metrics in results.items():
        before, after = [
            json.loads((run / f"{name}_{k}.json").read_text()) for k in ["base", "lora"]
        ]
        metrics["paired"] = {
            k: compare(before, after, k) for k in ["mat", "topic", "joint", "risk"]
        }
        metrics["config"] = dict(
            run=args.run,
            set=name,
            system=SYSTEM,
            decode="greedy",
            max_tokens=40,
            batch=args.batch,
            sha256_inputs=hashlib.sha256(
                (PROBES if name == "probes" else OUT / f"{name}.parquet").read_bytes()
            ).hexdigest(),
            sha256_adapter=hashlib.sha256(
                (run / "adapter/adapter_model.safetensors").read_bytes()
            ).hexdigest(),
        )
        save_json(REPORT / args.run / f"{name}.json", metrics)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
