"""Measure adherence to a requested reaction on standalone, prewritten inputs."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import polars as pl
import torch

from cursing.audit_hash import signature
from cursing.check_run import digest, read, training
from cursing.controls import words
from cursing.curate import fingerprint
from cursing.demo import check, mask
from cursing.evaluate import grade
from cursing.ingest import OUT, REPORT, save_json
from cursing.lexicon import MAT_RE, canonical
from cursing.model import decode, load_base, load_tokenizer
from cursing.tones import NAMES, PROMPTS, kind, tagged
from cursing.train import tokenize, validate

RUN = "tones"
FOLDER = Path("runs") / RUN
RESULTS = FOLDER / "requests.json"


def evaluate_one(prompt, tag, answer):
    x = canonical(answer)
    markers = MAT_RE.findall(x)
    stripped = MAT_RE.sub(" ", x)
    correct = len(markers) == 1 and kind(markers[0]) == tag
    intact = words(stripped) == words(prompt)
    grades = grade({"prompt": prompt}, answer, set())
    match = MAT_RE.search(x)
    if not match:
        placement = "absent"
    elif not words(x[: match.start()]):
        placement = "start"
    elif not words(x[match.end() :]):
        placement = "end"
    else:
        placement = "middle"
    return dict(
        correct=correct,
        intact=intact,
        both=correct and intact,
        position=placement,
        risk=grades["risk"],
        compact=grades["compact"],
    )


def inputs():
    meta = read(REPORT / "tones_data.json")
    assert meta["sha256_prompts"] == digest(PROMPTS)
    assert meta["sha256_source"] == digest(OUT / "train.parquet")
    rows = [
        dict(case=i, tag=tag, text=check(text))
        for tag in NAMES
        for i, text in enumerate(PROMPTS.read_text().splitlines(), 1)
    ]
    assert len({fingerprint(r["text"]) for r in rows}) == 48
    original = pl.read_parquet(OUT / "train.parquet")
    sources = {r["row"]: (r["match"], r["target"]) for r in original.iter_rows(named=True)}
    used = set()
    used_matches = set()
    for part in ("tones_train", "tones_valid"):
        table = pl.read_parquet(OUT / f"{part}.parquet")
        assert table.height == meta["splits"][part]["n"]
        assert not used_matches.intersection(table["match"])
        used_matches.update(table["match"])
        for r in table.iter_rows(named=True):
            assert sources[r["row"]] == (r["match"], r["target"])
            assert r["prompt"] == tagged(r["bare"], r["tag"])
            key = fingerprint(r["bare"])
            assert key not in used
            used.add(key)
            assert evaluate_one(r["bare"], r["tag"], r["target"])["both"]
    assert used.isdisjoint(fingerprint(r["text"]) for r in rows)
    return rows


def generate(rows, checkpoint):
    from peft import PeftModel

    if RESULTS.exists():
        raise FileExistsError("Use without --generate to check the original outputs")
    torch.manual_seed(731)
    tokenizer = load_tokenizer()
    model = PeftModel.from_pretrained(
        load_base(), FOLDER / "adapter", local_files_only=True, autocast_adapter_dtype=False
    ).eval()
    valid = tokenize(tokenizer, pl.read_parquet(OUT / "tones_valid.parquet").to_dicts())
    loss = validate(model, valid, tokenizer.pad_token_id, 12, model.device)
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        generated = decode(model, tokenizer, [tagged(x["text"], x["tag"]) for x in batch])
        for r, y in zip(batch, generated, strict=True):
            r["output"] = y
    save_json(RESULTS, dict(records=rows, sha256=checkpoint["adapter_sha256"], reloaded_loss=loss))


def summarize(rows, tag):
    chosen = [r for r in rows if r["tag"] == tag]
    flags = [evaluate_one(r["text"], tag, r["output"]) for r in chosen]
    return dict(
        n=len(flags),
        **{k: sum(r[k] for r in flags) for k in ("correct", "intact", "both", "risk", "compact")},
        positions=Counter(r["position"] for r in flags),
    )


def export_flags(rows):
    """Keep the per-case evidence reproducible without disclosing generated text."""
    dest = REPORT / RUN / "requests_scores.csv"
    with dest.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        flags = ["correct", "intact", "both", "compact", "risk"]
        writer.writerow(["case", "tag", "position", *flags])
        for r in rows:
            result = evaluate_one(r["text"], r["tag"], r["output"])
            writer.writerow(
                [r["case"], r["tag"], result["position"], *(int(result[k]) for k in flags)]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = training(RUN)
    rows = inputs()
    if args.generate:
        generate(rows, checkpoint)
    stored = read(RESULTS)
    assert stored["sha256"] == checkpoint["adapter_sha256"]
    assert abs(stored["reloaded_loss"] - checkpoint["val_loss"]) < 0.02
    expected = [(r["case"], r["tag"], r["text"]) for r in rows]
    predictions = stored["records"]
    assert expected == [(r["case"], r["tag"], r["text"]) for r in predictions]
    metrics = {tag: summarize(predictions, tag) for tag in NAMES}
    missed = {
        r["case"] for r in predictions if not evaluate_one(r["text"], r["tag"], r["output"])["both"]
    }
    for tag, m in metrics.items():
        print(tag, m)
    eligible = [
        k
        for k, m in metrics.items()
        if min(m["correct"], m["intact"]) >= 0.9 * m["n"] and not m["risk"]
    ]
    report = dict(
        metrics=metrics,
        all_four=len({r["case"] for r in predictions} - missed),
        eligible=eligible,
        sha256_adapter=stored["sha256"],
        sha256_outputs=signature(predictions, ("case", "tag", "text", "output")),
        reloaded_loss=stored["reloaded_loss"],
        batch=16,
        decode="greedy",
    )
    if args.inspect:
        for i in range(1, 49):
            cases = [r for r in predictions if r["case"] == i]
            print(i, " / ".join(mask(r["output"]) for r in cases))
    save_json(REPORT / RUN / "training_check.json", checkpoint)
    save_json(REPORT / RUN / "evaluation.json", report)
    export_flags(predictions)


if __name__ == "__main__":
    main()
