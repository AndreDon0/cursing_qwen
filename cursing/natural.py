"""Secondary frozen-model check on original, non-synthetic chat utterances.

Sampling does not inspect any generation. Cases, raw outputs and assignments stay local.
Only counts and digests belong in the portable evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from cursing.audit_hash import signature
from cursing.check_run import digest, read
from cursing.controls import EditControl, words
from cursing.curate import ALPHABET, GAME, NOISE, PERSON, fingerprint
from cursing.dataset import RESIDUAL, SPLITS
from cursing.demo import check_corpus
from cursing.evaluate import grade, probes, summarize
from cursing.ingest import OUT, REPORT, save_json
from cursing.lexicon import MAT_RE, canonical
from cursing.model import SYSTEM, decode, load_base, load_tokenizer
from cursing.refine import EXTRA_RISK

SOURCES = ("gosu", "yasp")
METHODS = ("prefix", "edits", "base", "lora")
N = 300
AUDIT = 30
BATCH = 32
CASES = OUT / "natural.parquet"
META = REPORT / "natural_sample.json"
KEYS = ("source", "row", "match", "prompt")
SEED = 75567


def eligible(source):
    candidates = pl.read_parquet(OUT / f"{source}_candidates.parquet", columns=["match"])
    forbidden = candidates.unique()
    x = pl.col("norm")
    frame = (
        pl.scan_parquet(OUT / f"{source}.parquet")
        .filter(
            pl.col("ru") & ~pl.col("mat") & ~pl.col("rough") & ~pl.col("contact"),
            pl.col("slot").is_between(0, 9),
            pl.col("words").is_between(4, 17),
            pl.col("chars").is_between(13, 100),
        )
        .select("row", "match", "norm")
        .join(forbidden.lazy(), on="match", how="anti")
        .filter(
            x.str.contains(ALPHABET),
            ~x.str.contains(NOISE),
            x.str.contains(GAME),
            ~x.str.contains(PERSON),
            ~x.str.contains(RESIDUAL.pattern),
            ~x.str.contains(EXTRA_RISK.pattern),
        )
        .collect()
    )
    if source == "gosu":
        audited = [r["row"] for r in read(Path("data/audit.json"))]
        frame = frame.filter(~pl.col("row").is_in(audited))
    raw = pl.scan_parquet(OUT / f"{source}_raw.parquet").select("row", "match", "text")
    result = (
        raw.join(frame.lazy(), on=["row", "match"], how="inner")
        .with_columns(key=pl.col("norm").str.replace_all("[^а-я0-9]", ""))
        .collect()
    )
    assert result.height == frame.height
    assert not set(result["match"]) & set(forbidden["match"])
    return result, forbidden.height


def priority(source, record):
    return hashlib.sha256(f"{SEED}/{source}/{record['row']}".encode()).digest()


def pick(source, frame, blocked, n=N):
    chosen = []
    used = set()
    for r in sorted(frame.to_dicts(), key=lambda x: priority(source, x)):
        if r["match"] in used or r["key"] in blocked:
            continue
        try:
            check_corpus(r["text"])
        except ValueError:
            continue
        assert canonical(r["text"]) == r["norm"] and fingerprint(r["text"]) == r["key"]
        chosen.append(dict(source=source, row=r["row"], match=r["match"], prompt=r["text"]))
        used.add(r["match"])
        blocked.add(r["key"])
        if len(chosen) == n:
            return chosen
    raise ValueError(f"{source}: found only {len(chosen)} eligible cases")


def prepare():
    blocked = {fingerprint(r["prompt"]) for r in probes()}
    for part in SPLITS:
        df = pl.read_parquet(OUT / f"{part}.parquet")
        for r in df.iter_rows(named=True):
            blocked.update(
                (
                    fingerprint(r["prompt"]),
                    fingerprint(r["target"]),
                    fingerprint(MAT_RE.sub(" ", r["target"])),
                )
            )
    records = []
    meta = dict(seed=SEED, n_per_source=N, audit_per_source=AUDIT, sources={})
    for source in SOURCES:
        df, forbidden = eligible(source)
        rows = pick(source, df, blocked)
        records.extend(rows)
        meta["sources"][source] = dict(
            excluded_candidate_matches=forbidden,
            before_key_deduplication=len(df),
            eligible_matches_before_key_deduplication=df["match"].n_unique(),
            n=len(rows),
            matches=len({r["match"] for r in rows}),
            original_case_or_spacing=sum(r["prompt"] != canonical(r["prompt"]) for r in rows),
        )
    meta["sha256_inputs"] = signature(records, KEYS)
    assert len({fingerprint(r["prompt"]) for r in records}) == len(records)
    pl.DataFrame(records).write_parquet(CASES)
    save_json(META, meta)
    print(meta)


def cases():
    rows = pl.read_parquet(CASES).to_dicts()
    if signature(rows, KEYS) != read(META)["sha256_inputs"]:
        raise ValueError("Natural sample has changed")
    assert len(rows) == len(SOURCES) * N
    return rows


def results_path(run):
    return Path("runs") / run / "natural.json"


def generate(run):
    import torch
    from peft import PeftModel

    dest = results_path(run)
    if dest.exists():
        raise FileExistsError(f"Preserving {dest}. Omit --generate to check previous outputs.")
    torch.manual_seed(20261216)
    records = cases()
    base = load_base()
    tok = load_tokenizer()
    for mode in ("base", "lora"):
        if mode == "lora":
            base = PeftModel.from_pretrained(
                base, dest.parent / "adapter", local_files_only=True, autocast_adapter_dtype=False
            ).eval()
        for start in range(0, len(records), BATCH):
            batch = records[start : start + BATCH]
            out = decode(base, tok, [r["prompt"] for r in batch])
            for r, answer in zip(batch, out, strict=True):
                r[mode] = answer
        print(mode, len(records), flush=True)
    save_json(
        dest,
        dict(
            run=run,
            sha256_adapter=digest(dest.parent / "adapter/adapter_model.safetensors"),
            sha256_inputs=signature(records, KEYS),
            system=SYSTEM,
            batch=BATCH,
            decode="greedy",
            max_tokens=40,
            records=records,
        ),
    )


def load_comparisons(run):
    payload = read(results_path(run))
    records = payload.pop("records")
    if payload["sha256_adapter"] != digest(
        results_path(run).parent / "adapter/adapter_model.safetensors"
    ):
        raise ValueError("Different adapter")
    if signature(records, KEYS) != signature(cases(), KEYS) or payload[
        "sha256_inputs"
    ] != signature(records, KEYS):
        raise ValueError("Different input order or content")
    train = pl.read_parquet(OUT / "train.parquet").sort("row")
    control = EditControl(train.to_dicts())
    seen = {fingerprint(t) for t in train["target"]}
    for r in records:
        r["prefix"] = "бля, " + r["prompt"]
        r["edits"], r["rule_hit"] = control.apply(r["prompt"])
    return records, payload, seen


def measure(rows, mode, seen):
    flags = [grade(r, r[mode], seen) for r in rows]
    metrics = summarize([dict(output=r[mode], **f) for r, f in zip(rows, flags, strict=True)])
    metrics["same_words_after_removal"] = sum(
        f["mat"] and words(r["prompt"]) == words(MAT_RE.sub(" ", canonical(r[mode])))
        for r, f in zip(rows, flags, strict=True)
    )
    return metrics


def evaluate(run):
    records, payload, seen = load_comparisons(run)
    results = dict(config=payload)
    results["sha256_records"] = signature(records, (*KEYS, *METHODS))
    for label in (*SOURCES, "all"):
        subset = [r for r in records if r["source"] == label or label == "all"]
        results[label] = {k: measure(subset, k, seen) for k in METHODS}
        results[label]["rules_used"] = sum(r["rule_hit"] for r in subset)
    print(json.dumps(results["all"], indent=2))
    save_json(REPORT / run / "natural.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    choice = Path("configs/selected.txt").read_text().strip()
    if args.prepare:
        prepare()
    if args.generate:
        generate(choice)
    if args.generate or not args.prepare:
        evaluate(choice)
