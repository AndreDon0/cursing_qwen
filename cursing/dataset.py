"""Build paired data with source linkage and no exact prompt, match or target leakage."""

import argparse
import json
import re
from collections import Counter

import polars as pl

from cursing.curate import GAME_RE, VETO_RE, fingerprint
from cursing.ingest import OUT, REPORT, save_json
from cursing.lexicon import MAT_RE, canonical, russian_like
from cursing.refine import refine

REJECT = re.compile(
    r"(?:[a-z@<>/\\#\[\]{}_*]|[0-9]{5}|(?:\d\D{0,3}){5}|"
    r"\b(?:ответ|реплик[аиу]|редактор|перефразируй|объяснение|нейтральн[а-я]*|извини[а-я]*)\b)"
)
# Reject ambiguous literal uses and further directed or identity-related attacks.
RESIDUAL = re.compile(
    r"\b(?:[а-я]*сос[ну][а-я]*|щек[а-я]*|жр[еи][а-я]*|деб[еи][а-я]*|сра[тлн][а-я]*|"
    r"п[еи]с[ью][а-я]*|хач[а-я]*|ка[лг]ек[а-я]*|к[ао]л[еэ]к[а-я]*|даун[а-я]*|"
    r"пизда|сран[а-я]*|п[еия]д[а-я]*|к[ао]зел[а-я]*|псин[а-я]*|курв[а-я]*|пес|псы|"
    r"мраз[а-я]*|деб[а-я]*|нуб[а-я]*|бездар[а-я]*|овощ[а-я]*|имбиц[а-я]*|дцп[а-я]*|"
    r"шал[а-я]*|женщин[а-я]*|тянк[а-я]*|баб[а-я]*|бич[а-я]*|ущерб[а-я]*|малолет[а-я]*|"
    r"сосать|п[ао]длив[а-я]*|животн[а-я]*|ретард[а-я]*|больн[а-я]*|тупиц[а-я]*|нытик[а-я]*|"
    r"к[ао]нчен[а-я]*|азер[а-я]*|цыган[а-я]*|пинд[а-я]*|татар[а-я]*|обезьян[а-я]*|араб[а-я]*|"
    r"вырод[а-я]*|тупор[а-я]*|в[ао]ню[а-я]*|жирн[а-я]*|жоп[а-я]*|голов[а-я]*|отстал[а-я]*|"
    r"ватн[а-я]*|голый|губ[а-я]*|телк[а-я]*|минет[а-я]*|ебло|ливни|ливайте|неадекват[а-я]*)\b"
)
SPLITS = ["train", "valid", "test", "external"]


def anchor_words(text):
    """Approximate overlap of game terms. Prefix comparison handles short inflections."""
    return {m.group()[:4] for m in GAME_RE.finditer(canonical(text))}


def classify(raw, target):
    text = raw.strip().strip('«»"“”')
    x = canonical(text)
    if not x or x == "0":
        return "teacher_skip"
    if (
        "\n" in text
        or REJECT.search(x)
        or not russian_like(x)
        or not 6 <= len(text) <= 125
        or len(x.split()) < 2
    ):
        return "malformed"
    if MAT_RE.search(x) or VETO_RE.search(x):
        return "not_neutral"
    if RESIDUAL.search(x) or RESIDUAL.search(target):
        return "risk"
    if re.search(r"\bхуй\b", target) and not re.search(
        r"\b(?:один хуй|хуй знает|ясен хуй|не хуй|хуй кто|хуй пойм[а-я]*)\b", target
    ):
        return "ambiguous"
    if re.search(r"\bебать\b", target) and not re.match(
        r"^(?:(?:да|ну|ой|вот|это|лол|ух|ах|аа|оо|о) )?ебать\b", target
    ):
        return "ambiguous"
    if re.findall(r"\d+", x) != re.findall(r"\d+", target):
        return "number_change"
    if not (anchor_words(target) & anchor_words(x)):
        return "topic_missing"
    return "ok"


def assemble(table):
    # Keep one example per input and target (case/punctuation-insensitive), prefer
    # the main source. The external test never contributes to fitting.
    seen_prompts = set()
    seen_targets = set()
    rows = []
    reasons = {key: Counter() for key in ["gosu", "yasp"]}
    for r in table.sort(["source", "row"]).iter_rows(named=True):
        reason = classify(r["prompt"], r["norm"])
        cue = r["prompt"].strip().strip('«»"“”')
        key = fingerprint(cue)
        if reason == "ok":
            if key in seen_prompts or r["key"] in seen_targets:
                reason = "duplicate"
            else:
                seen_prompts.add(key)
                seen_targets.add(r["key"])
                rows.append(
                    dict(
                        source=r["source"],
                        row=r["row"],
                        match=r["match"],
                        split=r["split"] if r["source"] == "gosu" else "external",
                        prompt=cue,
                        target=r["norm"],
                        marker=r["marker"],
                        topic=r["topic"],
                    )
                )
        reasons[r["source"]][reason] += 1
    result = pl.DataFrame(rows)
    assert result.n_unique(["source", "match", "split"]) == result.n_unique(["source", "match"])
    return result, reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="Write candidates for the semantic check"
    )
    args = parser.parse_args()
    df = pl.concat(
        [
            pl.read_parquet(OUT / f"{s}_candidates.parquet").with_columns(source=pl.lit(s))
            for s in ["gosu", "yasp"]
        ]
    )
    annotations = pl.read_ndjson(OUT / "neutral.jsonl").with_columns(pl.col("row").cast(pl.UInt32))
    paired = df.join(annotations, on=["source", "row"], validate="1:1")
    if len(paired) != len(df) or len(paired) != len(annotations):
        raise ValueError("Annotation coverage mismatch")
    result, counts = assemble(paired)
    if args.prepare:
        result.write_parquet(OUT / "paired.parquet")
        print(counts)
        return
    review = pl.read_parquet(OUT / "review.parquet")
    reviewed = result.join(review, on=["source", "row"], validate="1:1")
    if len(reviewed) != len(result) or len(reviewed) != len(review):
        raise ValueError("Review coverage mismatch")
    result, final_counts = refine(reviewed.filter(pl.col("decision") == 1).sort(["source", "row"]))
    metrics = dict(
        decisions=counts,
        refinement=final_counts,
        quality_review=reviewed.group_by("source", "decision")
        .len()
        .sort("source", "decision")
        .to_dicts(),
        splits={},
    )
    for name in SPLITS:
        split = result.filter(pl.col("split") == name)
        if not len(split):
            raise ValueError(f"No data for {name}")
        split.write_parquet(OUT / f"{name}.parquet", compression="zstd")
        metrics["splits"][name] = dict(
            n=len(split),
            matches=split["match"].n_unique(),
            markers=split["marker"].n_unique(),
            median_chars=split["target"].str.len_chars().median(),
        )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    save_json(REPORT / "dataset.json", metrics)


if __name__ == "__main__":
    main()
