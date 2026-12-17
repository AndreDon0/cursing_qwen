"""Descriptive check of the existing live stochastic mode. Never used to select an adapter."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel

from cursing.audit_hash import signature
from cursing.check_run import read
from cursing.ingest import REPORT, save_json
from cursing.model import decode, load_base, load_tokenizer
from cursing.natural import BATCH, KEYS, load_comparisons, measure

SEEDS = (422, 617, 20261216)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    run = Path("configs/selected.txt").read_text().strip()
    folder = Path("runs") / run
    rows, meta, seen = load_comparisons(run)
    meta.update(decode="sample", temperature=0.8, top_k=20, top_p=0.9)
    report = {"config": meta, "greedy": measure(rows, "lora", seen), "draws": []}
    if args.generate:
        model = PeftModel.from_pretrained(
            load_base(), folder / "adapter", local_files_only=True, autocast_adapter_dtype=False
        ).eval()
        tok = load_tokenizer()
    for seed in SEEDS:
        path = folder / f"sampling_{seed}.json"
        if args.generate and not path.exists():
            torch.manual_seed(seed)
            outputs = []
            for i in range(0, len(rows), BATCH):
                batch = rows[i : i + BATCH]
                outputs.extend(decode(model, tok, [r["prompt"] for r in batch], temperature=0.8))
            save_json(path, dict(outputs=outputs, seed=seed, config=meta))
        record = read(path)
        if record["config"] != meta or record["seed"] != seed:
            raise ValueError(f"{path} does not match the current run")
        for r, answer in zip(rows, record["outputs"], strict=True):
            r["sample"] = answer
        stats = measure(rows, "sample", seen)
        report["draws"].append(dict(seed=seed, sha256=signature(rows, (*KEYS, "sample")), **stats))
        print(seed, stats, flush=True)
    save_json(REPORT / run / "sampling.json", report)


if __name__ == "__main__":
    main()
