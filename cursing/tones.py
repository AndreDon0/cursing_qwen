"""Optional, strictly separate experiment on user-directed interjections."""

import hashlib
import re
from collections import Counter
from pathlib import Path

import polars as pl

from cursing.curate import fingerprint
from cursing.dataset import anchor_words
from cursing.ingest import OUT, REPORT, save_json
from cursing.lexicon import MAT_RE

PROMPTS = Path("data/tone_prompts.txt")
NAMES = {"annoyed": "Досада", "surprise": "Удивление", "shock": "Шок", "praise": "Одобрение"}
LABELS = {
    "annoyed": re.compile(r"бл(?:я|ят|ять|ядь)"),
    "surprise": re.compile(r"ебать"),
    "shock": re.compile(r"пиздец"),
    "praise": re.compile(r"заебись|пиздато"),
}


def kind(marker):
    return next((k for k, rx in LABELS.items() if rx.fullmatch(marker)), None)


def tagged(text, tag):
    """The model sees only the user's tone choice, not a list of any swear words."""
    return f"Реакция — {NAMES[tag].lower()}. Сохрани слова фразы.\n{text}"


def strip_marker(text):
    bare = MAT_RE.sub(" ", text)
    bare = re.sub(r"\s+([.,!?])", r"\1", bare)
    return " ".join(bare.strip(" ,.:;-!?").split())


def prepare():
    from cursing.demo import check

    original = pl.read_parquet(OUT / "train.parquet").sort("row")
    prompts = PROMPTS.read_text().splitlines()
    trial = {fingerprint(check(x)) for x in prompts}
    assert len(prompts) == len(trial) == 48
    source_keys = {fingerprint(t) for t in original["prompt"]} | {
        fingerprint(t) for t in original["target"]
    }
    assert trial.isdisjoint(source_keys)
    used = set()
    parts = {"tones_train": [], "tones_valid": []}
    for r in original.iter_rows(named=True):
        tag = kind(r["marker"])
        if not tag:
            continue
        target = r["target"]
        assert MAT_RE.findall(target) == [r["marker"]]
        text = strip_marker(target)
        key = fingerprint(text)
        if key in used or not anchor_words(text) or len(text.split()) < 3:
            continue
        try:
            check(text)
        except ValueError:
            continue
        used.add(key)
        group = hashlib.sha256(f"tones-36/{r['match']}".encode()).digest()
        part = "tones_valid" if int.from_bytes(group[:4], "big") % 10 == 0 else "tones_train"
        parts[part].append(
            dict(
                source=r["source"],
                row=r["row"],
                match=r["match"],
                tag=tag,
                bare=text,
                prompt=tagged(text, tag),
                target=target,
                marker=r["marker"],
            )
        )
    assert trial.isdisjoint(used)
    assert not {r["match"] for r in parts["tones_train"]} & {
        r["match"] for r in parts["tones_valid"]
    }
    info = dict(
        sha256_prompts=hashlib.sha256(PROMPTS.read_bytes()).hexdigest(),
        sha256_source=hashlib.sha256((OUT / "train.parquet").read_bytes()).hexdigest(),
        splits={},
    )
    for name, rows in parts.items():
        table = pl.DataFrame(rows)
        assert set(table["tag"]) == NAMES.keys()
        table.write_parquet(OUT / f"{name}.parquet", compression="zstd")
        info["splits"][name] = dict(
            n=len(rows), matches=table["match"].n_unique(), counts=Counter(table["tag"])
        )
    save_json(REPORT / "tones_data.json", info)
    print(info)


if __name__ == "__main__":
    prepare()
