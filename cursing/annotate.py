"""Generate ONLY neutral source prompts from actual game utterances. Checkpoint each batch."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import polars as pl

from cursing.ingest import OUT, save_json
from cursing.metrics import Recorder
from cursing.model import TEACHER, decode, load_base, load_tokenizer


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=80)
    parser.add_argument(
        "--pilot", type=int, default=0, help="Inspect N training cases in a separate file"
    )
    parser.add_argument("--port", type=int, default=19868)
    parser.add_argument(
        "--first-pilot", action="store_true", help="Recover the original 240-row pilot"
    )
    args = parser.parse_args()
    if args.first_pilot and (args.pilot != 240 or args.batch != 80):
        parser.error("--first-pilot requires --pilot 240 --batch 80")
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the local CUDA host")
    torch.set_num_threads(4)
    name = f"pilot-{args.pilot}" if args.pilot else "neutral"
    teacher = TEACHER
    if args.first_pilot:
        name = "pilot"
        teacher = Path("configs/first_teacher.txt").read_text().strip()
    dest = OUT / f"{name}.jsonl"
    logdir = Path("runs") / name
    logdir.mkdir(parents=True, exist_ok=True)
    metadata = logdir / "config.json"
    files = [OUT / f"{s}_candidates.parquet" for s in ["gosu", "yasp"]]
    config = dict(
        teacher=teacher,
        model=json.loads(Path("data/sources/qwen.json").read_text())["sha"],
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        max_new=40,
        decoding="greedy",
        batch=args.batch,
        pilot=args.pilot,
    )
    if metadata.exists() and json.loads(metadata.read_text()) != config:
        raise ValueError("Inputs changed. Use a fresh annotation file and run directory.")
    save_json(metadata, config)
    df = pl.concat(
        [pl.read_parquet(p).with_columns(source=pl.lit(p.name.split("_")[0])) for p in files]
    )
    if args.pilot:
        df = df.filter((pl.col("split") == "train") & (pl.col("source") == "gosu")).sample(
            n=args.pilot, seed=217
        )
    seen = set()
    if dest.exists():
        with dest.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                record = json.loads(line)
                seen.add((record["source"], record["row"]))
    entries = [r for r in df.select("source", "row", "norm").iter_rows() if r[:2] not in seen]
    if not entries:
        print("Already annotated")
        return
    print(f"{len(entries)} remaining, {len(seen)} complete", flush=True)
    tokenizer = load_tokenizer()
    model = load_base()
    logger = Recorder(logdir / "metrics.jsonl", name, args.port)
    torch.cuda.reset_peak_memory_stats()
    entries.sort(key=lambda t: len(t[2]))
    total = len(seen)
    started = time.monotonic()
    with dest.open("a") as out:
        for i in range(0, len(entries), args.batch):
            batch = entries[i : i + args.batch]
            answers = decode(
                model, tokenizer, [x[2] for x in batch], teacher, max_new=config["max_new"]
            )
            for (source, row, _), answer in zip(batch, answers, strict=True):
                out.write(
                    json.dumps(dict(source=source, row=row, prompt=answer), ensure_ascii=False)
                    + "\n"
                )
            out.flush()
            total += len(batch)
            if (i // args.batch) % 5 == 0 or total == df.height:
                logger.log(
                    prepared=total,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    rows_per_second=(total - len(seen)) / (time.monotonic() - started),
                )
    print("Annotation complete", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
