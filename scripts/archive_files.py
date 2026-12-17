"""Public inputs to the two archives. Never gather arbitrary data, reports or run outputs."""

import json
import re
from pathlib import Path

PROVENANCE = [
    Path(f"data/sources/{source}.json")
    for source in ("alternatives", "gosu", "klamas", "pikabu", "qwen", "yasp")
]
AUDITS = ("audit", "audit_hashes", "manifest", "natural_audit", "pair_audit", "probe_audit")
CORPUS = (
    "dataset",
    "forum",
    "forum_pairs",
    "funnel",
    "ingest",
    "integrity",
    "lexical_audit",
    "natural_sample",
    "pair_audit",
    "pairs",
    "pilots",
    "profile",
    "selection",
    "sensitivity",
)


def selection():
    selected = Path("configs/selected.txt").read_text().strip()
    stored = json.loads(Path("reports/selection.json").read_text())
    models = list(stored["runs"])
    if (
        selected not in models
        or selected != stored["selected"]
        or "tones" in models
        or any(not re.fullmatch(r"[a-z0-9_-]+", m) for m in models)
    ):
        raise ValueError("Selected model and selection record disagree or have invalid names")
    if Path("reports/tones/evaluation.json").is_file():
        models.append("tones")
    return selected, models


def public_files(selected, models):
    yield Path("data/probes.tsv")
    for name in AUDITS:
        yield Path(f"data/{name}.json")
    for name in CORPUS:
        yield Path(f"reports/{name}.json")
    for model in models:
        folder = Path("reports") / model
        yield folder / "training_check.json"
        yield folder / "monitoring.json"
        if model != selected:
            yield folder / "grafana.png"
        if model == "tones":
            yield Path("data/tone_prompts.txt")
            yield Path("configs/tones.json")
            yield Path("reports/tones_data.json")
            yield folder / "evaluation.json"
            yield folder / "requests_scores.csv"
            continue
        datasets = ["valid"]
        if model == selected:
            datasets.extend(["test", "external", "probes"])
            for name in ("blind", "natural", "natural_audit", "sampling"):
                yield folder / f"{name}.json"
            for name in ("test", "external"):
                yield folder / f"{name}_scores.csv"
        for dataset in datasets:
            for suffix in ("", "_check", "_controls"):
                yield folder / f"{dataset}{suffix}.json"
