"""Recompute counts and match-level intervals from the classroom bundle, without chat, CUDA or internet."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def verify_hashes(root):
    paths = set()
    for entry in (root / "SHA256SUMS").read_text().splitlines():
        sha, name = entry.split("  ", 1)
        p = root / name
        assert p.resolve().is_relative_to(root.resolve()) and name not in paths
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, name
        paths.add(name)
    return len(paths)


def interval(rows, alternative="edits"):
    """Independently implement the paired bootstrap with NumPy weights per match."""
    groups = {}
    delta = [r["lora"] - r[alternative] for r in rows]
    for r in rows:
        groups.setdefault(r["cluster"], len(groups))
    starts = [groups[r["cluster"]] for r in rows]
    n = len(groups)
    count = np.bincount(starts)
    change = np.bincount(starts, weights=delta)
    rng = np.random.default_rng(617)
    stats = []
    for _ in range(40):
        ids = rng.integers(0, n, (100, n))
        stats.extend(change[ids].sum(axis=1) / count[ids].sum(axis=1))
    return dict(
        gained=delta.count(1),
        lost=delta.count(-1),
        clusters=n,
        delta=sum(delta) / len(delta),
        ci95=np.percentile(stats, [2.5, 97.5]).tolist(),
    )


def check_control(folder, subset, split):
    report = read(folder / f"{subset}_controls.json")
    with (folder / f"{subset}_scores.csv").open(newline="") as src:
        reader = csv.DictReader(src)
        assert reader.fieldnames == [
            "cluster",
            "near",
            "nontrivial",
            "rule_hit",
            "prefix",
            "edits",
            "base",
            "lora",
        ]
        rows = [{k: int(v) for k, v in row.items()} for row in reader]
    assert len(rows) == split["n"]
    assert {r["cluster"] for r in rows} == set(range(1, split["matches"] + 1))
    assert all(v in (0, 1) for r in rows for k, v in r.items() if k != "cluster")
    counts = {k: sum(r[k] for r in rows) for k in ("prefix", "edits", "base", "lora")}
    assert all(v == report[k]["same_words"] for k, v in counts.items())
    assert sum(r["rule_hit"] for r in rows) == report["rules_used"]
    for comparison in ("prefix", "edits", "base"):
        assert interval(rows, comparison) == report["paired_words"][comparison]
    for key, field, bit in [
        ("far_from_train", "near", 0),
        ("nontrivial", "nontrivial", 1),
        ("rule_hit", "rule_hit", 1),
        ("fallback", "rule_hit", 0),
    ]:
        part = [r for r in rows if r[field] == bit]
        saved = report["sensitivity"][key]
        assert saved["n"] == len(part)
        assert interval(part) == saved["paired_vs_edits"]
        assert {k: sum(r[k] for r in part) for k in counts} == saved["same_words"]
    low, high = interval(rows)["ci95"]
    print(
        f"{subset}: {counts['lora']}/{len(rows)} vs {counts['edits']}/{len(rows)}, "
        f"95% CI [{low * 100:.2f}, {high * 100:.2f}] pp"
    )


def check_demo(root, folder):
    data = root / "evidence/data"
    examples = json.loads(
        (root / "demo.html").read_text().split("const all = ", 1)[1].split(";\n", 1)[0]
    )
    votes = read(data / "probe_audit.json")["votes"]
    report = read(folder / "blind.json")
    automatic = read(folder / "probes.json")
    with (data / "probes.tsv").open() as f:
        prompts = list(csv.DictReader(f, delimiter="\t"))
    assert [r["prompt"] for r in examples] == [r["prompt"] for r in prompts]
    assert [r["row"] for r in examples] == list(range(1, 61))
    for mode in ("base", "lora"):
        outcomes = Counter()
        good = markers = 0
        for row in examples:
            key = f"{mode}-{row['row']:02d}"
            a, b = [v[key] for v in votes.values()]
            outcomes[a + b] += 1
            reply = row[mode]
            assert reply["raw"] is None
            assert reply["verdict"] == (a if a == b else "split")
            good += int(a == b == "G" and reply["mat"])
            markers += int(reply["mat"])
        assert outcomes == report[mode]["confusion"]
        assert good == report[mode]["both_good_mat"]
        assert markers == automatic[mode]["mat"]
        print(
            f"{mode}: {markers} mat, {good} mat and two positive judgments out of {len(examples)}"
        )


def check_natural(evidence, folder):
    votes = read(evidence / "data/natural_audit.json")["votes"]
    info = read(evidence / "reports/natural_sample.json")
    audit = read(folder / "natural_audit.json")
    metrics = read(folder / "natural.json")
    varied = read(folder / "sampling.json")
    assert info["sha256_inputs"] == metrics["config"]["sha256_inputs"]
    assert (
        metrics["config"]["sha256_adapter"]
        == read(folder / "training_check.json")["adapter_sha256"]
    )
    assert varied["greedy"] == metrics["all"]["lora"]
    assert [r["seed"] for r in varied["draws"]] == [422, 617, 20261216]
    matches = audit["matched"]
    assert set(matches) == set(votes["a"]) == set(votes["b"])
    assert len(matches) == audit["distinct"]["n"]
    assert sum(v == votes["b"][k] for k, v in votes["a"].items()) == audit["distinct"]["agree"]
    for mode in ("prefix", "edits", "base", "lora"):
        keys = [key for key in matches if mode in key.split("/")[-1].split(",")]
        assert len({tuple(k.split("/")[:2]) for k in keys}) == len(keys)
        for src in ("gosu", "yasp", "all"):
            part = [k for k in keys if src == "all" or k.startswith(src + "/")]
            assert len(part) == info["audit_per_source"] * (2 if src == "all" else 1)
            summary = audit[src][mode]
            assert len(part) == summary["n"]
            pairs = [(votes["a"][k], votes["b"][k]) for k in part]
            assert sum(a[0] == b[0] == "G" for a, b in pairs) == summary["both_faithful"]
            assert sum(a[1] == b[1] == "+" for a, b in pairs) == summary["both_plausible"]
            assert sum("!" in a + b for a, b in pairs) == summary["personal_flagged"]
            assert sum(matches[k] for k in part) == summary["mat"]
            assert (
                sum(matches[k] and votes["a"][k] == votes["b"][k] == "G+" for k in part)
                == summary["success"]
            )
        for metric in ("n", "mat", "joint", "seen", "same_words_after_removal"):
            assert metrics["all"][mode][metric] == sum(
                metrics[s][mode][metric] for s in ("gosu", "yasp")
            )
        print(f"Natural chat, {mode}: {summary['success']}/{summary['n']} passed all criteria")


def check_training(evidence, name):
    run = evidence / "runs" / name
    reports = evidence / "reports" / name
    config = read(run / "config.json")
    summary = read(run / "summary.json")
    best = read(run / "best.json")
    check = read(reports / "training_check.json")
    log = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    steps = [e for e in log if "loss" in e]
    assert set(r["run"] for r in log) == {name}
    assert [e["step"] for e in steps] == list(range(1, summary["steps"] + 1))
    assert summary["skipped"] == 0 and steps[-1]["examples"] == summary["examples"]
    assert summary["examples"] == config["examples"] * config["args"]["epochs"]
    assert summary["steps"] == config["steps"] == check["steps_checked"]
    assert config["stage"] == 2 and config["world_size"] == 1
    assert config["trainable"] == check["trainable"]
    minimum = min((e["val_loss"], e["step"]) for e in log if "val_loss" in e and e["step"])
    assert minimum == (best["val_loss"], best["step"]) == (summary["best"], summary["best_step"])
    assert minimum == (check["val_loss"], check["best_step"])
    assert log[0]["val_loss"] == summary["initial"] == check["initial_val_loss"]
    monitoring = read(reports / "monitoring.json")
    assert monitoring["panels"] == 8 and len(monitoring["metrics"]) == 9
    for metric, series in monitoring["metrics"].items():
        values = [entry[metric] for entry in log if metric in entry]
        assert 1 <= series["distinct"] <= min(len(set(values)), series["samples"])
        assert values[-1] == series["last"], (name, metric)
    print(f"{name}: {len(steps)} steps, minimum validation NLL {minimum[0]:.6f}")
    return config, check


def check_tones(evidence, main_config):
    folder = evidence / "reports/tones"
    config, check = check_training(evidence, "tones")
    settings = read(evidence / "configs/tones.json")
    info = read(evidence / "reports/tones_data.json")
    report = read(folder / "evaluation.json")
    prompts = (evidence / "data/tone_prompts.txt").read_bytes()
    assert hashlib.sha256(prompts).hexdigest() == info["sha256_prompts"]
    n = len(set(prompts.splitlines()))
    assert n == len(prompts.splitlines()) == 48
    assert main_config["source_hashes"]["train"] == info["sha256_source"]
    assert config["args"]["tones"] and config["args"]["balanced"]
    for side, field in [("tones_train", "examples"), ("tones_valid", "valid")]:
        split = info["splits"][side]
        assert split["matches"] <= split["n"] == sum(split["counts"].values()) == config[field]
    assert settings["sha256_adapter"] == report["sha256_adapter"] == check["adapter_sha256"]
    assert abs(report["reloaded_loss"] - check["val_loss"]) < 0.02
    with (folder / "requests_scores.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    keys = ("correct", "intact", "both", "compact", "risk")
    assert all(r[k] in ("0", "1") for r in rows for k in keys)
    assert all(int(r["both"]) == int(r["intact"]) * int(r["correct"]) for r in rows)
    tags = set(report["metrics"])
    assert tags == {"annoyed", "surprise", "shock", "praise"} == {r["tag"] for r in rows}
    eligible = set()
    for tag, summary in report["metrics"].items():
        part = [r for r in rows if r["tag"] == tag]
        assert sorted(int(r["case"]) for r in part) == list(range(1, n + 1))
        assert summary["n"] == n
        assert Counter(r["position"] for r in part) == summary["positions"]
        counts = {k: sum(int(r[k]) for r in part) for k in keys}
        assert all(summary[k] == counts[k] for k in keys)
        if min(counts["correct"], counts["intact"]) >= 0.9 * n and not counts["risk"]:
            eligible.add(tag)
    assert set(settings["enabled"]) <= eligible == set(report["eligible"])
    assert n - len({r["case"] for r in rows if r["both"] == "0"}) == report["all_four"]
    print(f"Requested marker and intact words: {sum(int(r['both']) for r in rows)}/{len(rows)}")


def verify(root):
    if not __debug__:
        raise RuntimeError("Run without -O so integrity checks remain active")
    files = verify_hashes(root)
    evidence = root / "evidence"
    reports = evidence / "reports"
    manifest = read(evidence / "data/manifest.json")
    size = sum(r["size"] for r in manifest)
    assert len(manifest) == len({r["path"] for r in manifest}) == 39 and size < 10**11
    print(f"{files} offline files verified, {len(manifest)} source files listed, {size:,} bytes")
    forum = read(reports / "forum.json")
    assert forum["comments"] == sum(x["n"] for x in forum["relations"])
    assert forum["ru_pairs"] == read(reports / "forum_pairs.json")["n"]
    pairs = read(reports / "pairs.json")
    for s in (pairs["gosu"]["20"], pairs["yasp"]["20"], read(reports / "forum_pairs.json")):
        assert s["n"] == s["prior"] + s["no_prior"]
        assert math.isclose(
            s["after_mat"] / s["prior"] - s["after_clean"] / s["no_prior"], s["difference"]
        )
    dataset = read(reports / "dataset.json")
    for k in ("gosu", "yasp"):
        sources = read(reports / "funnel.json")[k]
        assert sum(dataset["decisions"][k].values()) == sources["capped"]
        assert dataset["decisions"][k]["ok"] == sum(
            a["len"] for a in dataset["quality_review"] if a["source"] == k
        )
        assert sum(dataset["refinement"][k].values()) == sum(
            a["len"] for a in dataset["quality_review"] if a["source"] == k and a["decision"] == 1
        )
    selection = read(reports / "selection.json")
    best = {}
    configs = {}
    for name, recs in selection["runs"].items():
        configs[name], check = check_training(evidence, name)
        assert check["adapter_sha256"] == recs["sha256"]
        assert check["best_step"] == recs["checkpoint_step"]
        assert check["val_loss"] == recs["val_loss"]
        assert configs[name]["args"]["balanced"] == recs["balanced"]
        assert configs[name]["examples"] == dataset["splits"]["train"]["n"]
        best[name] = check["val_loss"]
    chosen = min(best, key=best.get)
    assert chosen == selection["selected"]
    folder = reports / chosen
    for part in ("test", "external"):
        check_control(folder, part, dataset["splits"][part])
    check_demo(root, folder)
    check_natural(evidence, folder)
    if (reports / "tones/evaluation.json").is_file():
        check_tones(evidence, configs[chosen])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output"))
    verify(parser.parse_args().root)
