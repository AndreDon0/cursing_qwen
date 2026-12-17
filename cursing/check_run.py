"""Cross-check a completed experiment, including the saved adapter and decoded rows.

This command does not touch the GPU. Use --sets valid before selecting a model.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

import duckdb
import polars as pl
import torch
from safetensors import safe_open

from cursing.curate import fingerprint
from cursing.evaluate import PROBES, cases_for, compare, grade, summarize
from cursing.ingest import OUT, REPORT, save_json
from cursing.lexicon import MAT_RE, canonical
from cursing.validate import check


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def clean_copy(phrase, output):
    """Literal lexical carryover after removing identified profanity and punctuation."""
    return fingerprint(phrase) == fingerprint(MAT_RE.sub(" ", canonical(output)))


def shortcuts(train):
    cues = {"вот это ": {"ебать"}, "зачем ": {"нахуй", "нахуя"}}
    pairs = list(train.select("prompt", "target", "marker").iter_rows())
    counts = dict(
        lexical_copy=sum(clean_copy(p, t) for p, t, _ in pairs),
        rows=len(pairs),
        cues=[],
    )
    for cue, markers in cues.items():
        subset = [m for p, _, m in pairs if canonical(p).startswith(cue)]
        counts["cues"].append(
            dict(
                start=cue.strip(), n=len(subset), frequent_members=sum(m in markers for m in subset)
            )
        )
    return counts


def nearby(xs, ys):
    """Count near-duplicates across splits. All edit distances use normalized keys."""
    # DuckDB's levenshtein counts UTF-8 bytes here. Encode each distinct symbol
    # as a unique single byte so deletion of one Cyrillic letter costs exactly 1.
    alphabet = sorted(set("".join(xs)) | set("".join(ys)))
    check(len(alphabet) <= 94, "Expected normalized Russian letters and digits")
    translation = {ord(c): i + 33 for i, c in enumerate(alphabet)}
    xs = [x.translate(translation) for x in xs]
    ys = [y.translate(translation) for y in ys]
    q = duckdb.connect(config={"threads": 8})
    q.register("a", pl.DataFrame({"i": range(len(xs)), "k": list(xs)}).to_arrow())
    q.register("b", pl.DataFrame({"k": list(ys)}).to_arrow())
    matches = q.execute(
        """
        select distinct a.i from a join b
        on length(a.k) between length(b.k)-2 and length(b.k)+2
        where levenshtein(a.k,b.k)<=2
        """
    ).fetchall()
    q.close()
    return {i for (i,) in matches}


def related_to_training(cases, train):
    """Flag close prompts and targets and the same target without its mat marker."""
    near_p = nearby(
        [fingerprint(c["prompt"]) for c in cases], {fingerprint(s) for s in train["prompt"]}
    )
    near_t = set()
    stripped = set()
    if cases and "target" in cases[0]:
        near_t = nearby(
            [fingerprint(c["target"]) for c in cases], {fingerprint(s) for s in train["target"]}
        )
        bare = {fingerprint(MAT_RE.sub(" ", t)) for t in train["target"]}
        stripped = {
            i for i, c in enumerate(cases) if fingerprint(MAT_RE.sub(" ", c["target"])) in bare
        }
    return near_p, near_t, stripped


def training(run):
    folder = Path("runs") / run
    config, best, summary = [read(folder / f"{n}.json") for n in ("config", "best", "summary")]
    for name, sha in config["source_hashes"].items():
        check(sha == digest(OUT / f"{name}.parquet"), f"Split changed since training: {name}")
    log = [json.loads(row) for row in (folder / "metrics.jsonl").read_text().splitlines()]
    steps = [e for e in log if "loss" in e]
    val = [e for e in log if "val_loss" in e and e["step"] > 0]
    check([s["step"] for s in steps] == list(range(1, summary["steps"] + 1)), "Missing step")
    check(summary["steps"] == config["steps"] and summary["skipped"] == 0, "Training unfinished")
    check(config["stage"] == 2 and config["world_size"] == 1, "Unexpected setup")
    check(steps[-1]["examples"] == summary["examples"], "Missing examples")
    if not config["args"]["steps"]:
        epochs = config["args"]["epochs"]
        check(config["examples"] * epochs == summary["examples"], "Wrong epoch count")
        if not config["args"]["balanced"]:
            check(config["target_tokens"] * epochs == summary["target_tokens"], "Token count")
    chosen = min(val, key=lambda x: x["val_loss"])
    check(chosen["step"] == summary["best_step"] == best["step"], "Checkpoint mismatch")
    check(chosen["val_loss"] == summary["best"] == best["val_loss"], "Loss mismatch")
    check(max(s["peak_bytes"] for s in steps) <= summary["peak_bytes"], "Peak mismatch")
    for step in steps:
        check(all(math.isfinite(x) for x in step.values() if isinstance(x, float)), "Nonfinite log")
    # PEFT initializes B with zeros. Nonzero B matrices confirm actual updates.
    model = folder / "adapter/adapter_model.safetensors"
    adapter = read(folder / "adapter/adapter_config.json")
    check(adapter["r"] == config["args"]["rank"], "Rank mismatch")
    elements = 0
    norms = []
    with safe_open(str(model), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            w = handle.get_tensor(key).float()
            check(torch.isfinite(w).all(), "Nonfinite adapter weight")
            elements += w.numel()
            if key.endswith(".lora_B.weight"):
                norms.append(w.norm().item())
    check(elements == config["trainable"], "Unexpected saved parameter count")
    check(min(norms) > 0, "No updates on one or more projections")
    return dict(
        adapter_sha256=digest(model),
        adapter_bytes=model.stat().st_size,
        trainable=elements,
        nonzero_b_matrices=len(norms),
        steps_checked=len(steps),
        median_tokens_per_second=median(s["tokens_per_second"] for s in steps),
        best_step=chosen["step"],
        val_loss=chosen["val_loss"],
        initial_val_loss=log[0]["val_loss"],
        first_utc=log[0]["utc"],
        last_utc=log[-1]["utc"],
    )


def recheck(run, name, train, checkpoint):
    folder = Path("runs") / run
    report = read(REPORT / run / f"{name}.json")
    cases = cases_for(name)
    src = PROBES if name == "probes" else OUT / f"{name}.parquet"
    check(report["config"]["sha256_inputs"] == digest(src), "Different evaluation input")
    check(report["config"]["sha256_adapter"] == checkpoint["adapter_sha256"], "Different adapter")
    if name == "valid":
        # Separate HF inference versus training engine. BF16 kernels can differ slightly.
        for mode, key in [("base", "initial_val_loss"), ("lora", "val_loss")]:
            check(abs(report[mode]["nll"] - checkpoint[key]) < 0.02, f"Reload mismatch: {mode}")
    train_t = {fingerprint(s) for s in train["target"]}
    near_p, near_t, stripped_overlap = related_to_training(cases, train)
    related = near_p | near_t | stripped_overlap
    out = dict(
        rows=len(cases),
        close_prompts=len(near_p),
        close_targets=len(near_t),
        stripped_overlap=len(stripped_overlap),
        far_from_train=len(cases) - len(related),
    )
    results = {}
    for mode in ("prefix", "base", "lora"):
        rows = read(folder / f"{name}_{mode}.json")
        results[mode] = rows
        stripped = positions = 0
        far_joint = 0
        by_topic = {}
        for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
            check(all(case[k] == row[k] for k in ("row", "match", "prompt")), "Case mismatch")
            output = row["output"]
            scores = grade(case, output, train_t)
            check(all(row[k] == value for k, value in scores.items()), "Row score mismatch")
            stripped += row["mat"] and clean_copy(case["prompt"], output)
            positions += bool(row["mat"] and not row["leading"])
            if i not in related:
                far_joint += row["joint"]
            if name == "probes":
                c = by_topic.setdefault(case["topic"], Counter())
                c["n"] += 1
                for flag in ["mat", "topic", "joint", "risk"]:
                    c[flag] += row[flag]
        calc = summarize(rows)
        check(all(report[mode][k] == v for k, v in calc.items()), "Aggregate mismatch")
        if "nll" in report[mode]:
            check(math.isclose(math.exp(report[mode]["nll"]), report[mode]["perplexity"]), "PPL")
        out[mode] = dict(
            lexical_copy_with_mat=stripped,
            mat_not_initial=positions,
            joint_far_from_train=far_joint,
            by_topic=by_topic,
        )
    for k, paired in report["paired"].items():
        check(compare(results["base"], results["lora"], k) == paired, "Bootstrap mismatch")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--sets", nargs="+", choices=["valid", "test", "external", "probes"], default=["valid"]
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    train = pl.read_parquet(OUT / "train.parquet")
    audit = training(args.run)
    audit["train_shortcuts"] = shortcuts(train)
    print(audit, flush=True)
    save_json(REPORT / args.run / "training_check.json", audit)
    for name in args.sets:
        result = recheck(args.run, name, train, audit)
        print(name, result, flush=True)
        save_json(REPORT / args.run / f"{name}_check.json", result)
