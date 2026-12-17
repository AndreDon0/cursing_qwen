"""One-token offline consistency check. A ranking heuristic, never a human label."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import polars as pl

from cursing.ingest import OUT, save_json
from cursing.metrics import Recorder
from cursing.model import load_base, load_tokenizer, prompt

JUDGE = (
    "Проверь пару фраз из Dota 2. Сравни А (нейтральная) и Б (с матом). "
    "Поставь 1, если обе понятны и описывают одно и то же событие с той же точки зрения, "
    "а мат в Б выражает игровую эмоцию или усиливает оценку ситуации. "
    "Опечатки, жаргон и разница в тоне допустимы. "
    "Поставь 0 при смене смысла, личном оскорблении, угрозе, сексуальном содержании, "
    "травле или бессмыслице. Ответь только цифрой 1 или 0.\n"
    "А: Я проиграл мид. Б: я мид проебал. Ответ: 1\n"
    "А: Мы проиграли. Б: я проебал лайн. Ответ: 0\n"
    "А: Нет обзора. Б: блять нет вижена. Ответ: 1\n"
    "А: Где саппорт? Б: где этот саппорт ебаный. Ответ: 0"
)


def score(model, tokenizer, examples):
    import torch

    messages = [
        prompt(tokenizer, f"А: {r['prompt']}\nБ: {r['target']}\nОтвет:", JUDGE) for r in examples
    ]
    inputs = tokenizer(messages, add_special_tokens=False, return_tensors="pt", padding=True).to(
        model.device
    )
    zero, one = [tokenizer.encode(c, add_special_tokens=False) for c in "01"]
    if len(zero) != 1 or len(one) != 1:
        raise ValueError("Check tokenizer digits")
    with torch.inference_mode():
        scores = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        gap = scores[:, one[0]] - scores[:, zero[0]]
        choice = scores.argmax(-1)
        return gap.tolist(), (choice == one[0]).tolist(), (choice == zero[0]).tolist()


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=80)
    parser.add_argument("--port", type=int, default=19868)
    args = parser.parse_args()
    file = OUT / "paired.parquet"
    table = pl.read_parquet(file).sort(["source", "row"])
    record = Path("runs/review/config.json")
    config = dict(
        instruction=JUDGE, batch=args.batch, sha256=hashlib.sha256(file.read_bytes()).hexdigest()
    )
    if record.exists() and json.loads(record.read_text()) != config:
        raise ValueError("Use a new run for different inputs")
    save_json(record, config)
    model = load_base()
    tokenizer = load_tokenizer()
    torch.cuda.reset_peak_memory_stats()
    logger = Recorder(record.with_name("metrics.jsonl"), "review", args.port)
    started = time.monotonic()
    rows = []
    for i, chunk in enumerate(table.iter_slices(args.batch)):
        gap, one, zero = score(model, tokenizer, chunk.to_dicts())
        rows.append(
            chunk.select("source", "row").with_columns(
                gap=pl.Series(gap),
                decision=pl.Series(
                    [1 if a else 0 if b else -1 for a, b in zip(one, zero, strict=True)]
                ),
            )
        )
        if i % 5 == 0 or (i + 1) * args.batch >= len(table):
            n = min((i + 1) * args.batch, len(table))
            logger.log(
                prepared=n,
                peak_bytes=torch.cuda.max_memory_allocated(),
                rows_per_second=n / (time.monotonic() - started),
            )
    scored = pl.concat(rows)
    scored.write_parquet(OUT / "review.parquet")
    print(scored.group_by("decision").len().sort("decision"))


if __name__ == "__main__":
    main()
