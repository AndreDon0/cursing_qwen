"""Single-GPU BF16 LoRA, DeepSpeed ZeRO-2. The loss covers only the real chat answer and EOS."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F

from cursing.ingest import OUT, save_json
from cursing.metrics import Recorder
from cursing.model import SYSTEM, load_base, load_tokenizer, prompt


@dataclass
class Example:
    context: list[int]
    answer: list[int]


def tokenize(tokenizer, rows):
    prefixes = [prompt(tokenizer, row["prompt"]) for row in rows]
    texts = [r["target"] for r in rows]
    prefix_ids = tokenizer(prefixes, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    return [
        Example(c, a + [tokenizer.eos_token_id])
        for c, a in zip(prefix_ids, answer_ids, strict=True)
    ]


def collate(batch, pad_id, device):
    # Right-pad after EOS. The causal mask prevents any real token seeing padding,
    # including when the optimized SDPA path is used without an explicit attention mask.
    width = max(len(x.context) + len(x.answer) for x in batch)
    start = min(len(x.context) for x in batch)
    inputs = []
    labels = []
    actual = 0
    for item in batch:
        tokens = item.context + item.answer
        actual += len(tokens)
        padding = width - len(tokens)
        inputs.append(tokens + [pad_id] * padding)
        labels.append([-100] * (len(item.context) - start) + item.answer + [-100] * padding)
    # The logit at (t-1) predicts token t. The last input (EOS or pad) is never scored.
    ids = torch.tensor(inputs, dtype=torch.long, device=device)[:, :-1].contiguous()
    y = torch.tensor(labels, dtype=torch.long, device=device)
    return ids, y, actual


def nll(model, batch, pad_id, device):
    ids, labels, actual = collate(batch, pad_id, device)
    scores = model(input_ids=ids, use_cache=False, logits_to_keep=labels.shape[1]).logits
    total = F.cross_entropy(
        scores.flatten(0, 1).float(), labels.flatten(), ignore_index=-100, reduction="sum"
    )
    return total, sum(len(x.answer) for x in batch), actual


@torch.inference_mode()
def validate(model, examples, pad_id, batch_size, device):
    was_training = model.training
    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float64)
    count = 0
    for i in range(0, len(examples), batch_size):
        loss, n, _ = nll(model, examples[i : i + batch_size], pad_id, device)
        total += loss.double()
        count += n
    model.train(was_training)
    return total.item() / count


def anneal(step, steps, base):
    warmup = max(1, round(0.06 * steps))
    if step <= warmup:
        return base * step / warmup
    return base * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="dota")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--steps", type=int, default=0, help="Cap optimizer steps, e.g. for a smoke run"
    )
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--port", type=int, default=19868)
    parser.add_argument("--micro", type=int)
    parser.add_argument("--accumulate", type=int)
    parser.add_argument("--checkpoints", type=int, default=6)
    parser.add_argument("--config", default="configs/zero2.json")
    parser.add_argument(
        "--balanced", action="store_true", help="Reweight marker families in train only"
    )
    parser.add_argument(
        "--tones",
        action="store_true",
        help="Separate task using the reaction subsets from cursing.tones",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Use 192 training rows and a 48-row validation slice"
    )
    return parser.parse_args()


def train(args):
    import re
    from collections import Counter

    import deepspeed
    import peft
    import transformers
    from peft import LoraConfig, TaskType, get_peft_model

    from cursing.lexicon import FAMILIES

    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("This controlled run is configured for one local GPU")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The training configuration needs CUDA with BF16")
    if not re.fullmatch(r"[a-z0-9_-]+", args.run):
        raise ValueError("Use a short run name")
    logdir = Path("runs") / args.run
    if logdir.exists():
        raise FileExistsError(f"Choose a fresh --run, preserving {logdir}")
    config = json.loads(Path(args.config).read_text())
    if args.micro:
        config["train_micro_batch_size_per_gpu"] = args.micro
    if args.accumulate:
        config["gradient_accumulation_steps"] = args.accumulate
    micro = config["train_micro_batch_size_per_gpu"]
    gas = config["gradient_accumulation_steps"]
    total_batch = micro * gas
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda:0")
    tokenizer = load_tokenizer()
    partitions = ("tones_train", "tones_valid") if args.tones else ("train", "valid")
    train_df, val_df = [pl.read_parquet(OUT / f"{p}.parquet") for p in partitions]
    if args.smoke:
        train_df = train_df.head(192)
        val_df = val_df.head(48)
    training = tokenize(tokenizer, train_df.to_dicts())
    valid = tokenize(tokenizer, val_df.to_dicts())
    n_examples = len(training)
    if n_examples < gas:
        raise ValueError("Not enough training rows")
    print(f"Data: {n_examples} train, {len(valid)} valid", flush=True)
    family = [
        next(name for name, pattern in FAMILIES.items() if re.search(pattern, r))
        for r in train_df["marker"]
    ]
    if args.tones:
        family = train_df["tag"].to_list()
    freqs = Counter(family)
    weights = [1 / math.sqrt(freqs[f]) for f in family]
    # Group into near-equal optimizer batches; every supervised row participates
    # once per ordinary epoch, including the tail. Split each batch into GAS parts.
    per_epoch = math.ceil(n_examples / total_batch)
    steps = per_epoch * args.epochs
    if args.steps:
        steps = min(steps, args.steps)
    checks = {max(1, round(i * steps / args.checkpoints)) for i in range(1, args.checkpoints + 1)}
    model = load_base()
    model.config.use_cache = False
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    # Keep activation memory bounded even for the longest batch on the 24 GiB GPU.
    # Non-reentrant checkpointing works with the frozen embedding layer.
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    trainable, total = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    # Local torchrun sets rendezvous. No MPI, offload, custom CUDA extensions or web logging.
    engine, _, _, _ = deepspeed.initialize(
        model=model, optimizer=optimizer, model_parameters=params, config=config
    )
    if engine.zero_optimization_stage() != 2:
        raise ValueError("Expected ZeRO stage 2")
    logdir.mkdir(parents=True, exist_ok=False)
    logger = Recorder(logdir / "metrics.jsonl", args.run, args.port)
    save_json(
        logdir / "config.json",
        dict(
            args=vars(args),
            deepspeed=config,
            stage=engine.zero_optimization_stage(),
            world_size=engine.world_size,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            peft=peft.__version__,
            deepspeed_version=deepspeed.__version__,
            trainable=trainable,
            total=total,
            examples=n_examples,
            valid=len(valid),
            steps=steps,
            train_tokens=sum(len(e.context) + len(e.answer) for e in training),
            target_tokens=sum(len(e.answer) for e in training),
            system=SYSTEM,
            optimizer="AdamW (0.9, 0.95), weight decay 0.01",
            gradient_checkpointing="non-reentrant",
            alpha=2 * args.rank,
            source_hashes={
                name: hashlib.sha256((OUT / f"{name}.parquet").read_bytes()).hexdigest()
                for name in partitions
            },
        ),
    )
    torch.cuda.reset_peak_memory_stats()
    initial = validate(engine, valid, tokenizer.pad_token_id, micro, device)
    logger.log(step=0, val_loss=initial, examples=0, peak_bytes=torch.cuda.max_memory_allocated())
    engine.train()
    started = time.monotonic()
    best = float("inf")
    best_step = 0
    processed = step = tokens = targets = 0
    for _epoch in range(args.epochs):
        indices = list(range(n_examples))
        if args.balanced:
            indices = rng.choices(indices, weights=weights, k=n_examples)
        else:
            rng.shuffle(indices)
        for i in range(per_epoch):
            tic = time.monotonic()
            group = indices[i * n_examples // per_epoch : (i + 1) * n_examples // per_epoch]
            group.sort(key=lambda idx: len(training[idx].context) + len(training[idx].answer))
            step += 1
            lr = anneal(step, steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            group_labels = sum(len(training[j].answer) for j in group)
            accum = torch.zeros((), device=device)
            actual = 0
            for k in range(gas):
                subset = group[k * len(group) // gas : (k + 1) * len(group) // gas]
                batch = [training[j] for j in subset]
                summed, _, n = nll(engine, batch, tokenizer.pad_token_id, device)
                # DeepSpeed divides by GAS. Use the same token denominator for each microbatch.
                engine.backward(summed * (gas / group_labels))
                accum += summed.detach()
                actual += n
                engine.step()
            value = accum.item() / group_labels
            processed += len(group)
            tokens += actual
            targets += group_labels
            assert engine.global_steps == step
            if engine.skipped_steps:
                raise RuntimeError(f"Skipped step at {step}")
            logger.log(
                step=step,
                epoch=processed / n_examples,
                loss=value,
                learning_rate=lr,
                grad_norm=float(engine.get_global_grad_norm()),
                examples=processed,
                tokens_per_second=actual / (time.monotonic() - tic),
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
            if step in checks:
                v = validate(engine, valid, tokenizer.pad_token_id, micro, device)
                logger.log(step=step, val_loss=v)
                if v < best:
                    best = v
                    best_step = step
                    engine.module.save_pretrained(
                        logdir / "adapter", safe_serialization=True, save_embedding_layers=False
                    )
                    save_json(logdir / "best.json", dict(step=step, val_loss=v))
            if step == steps:
                break
        if step == steps:
            break
    save_json(
        logdir / "summary.json",
        dict(
            steps=step,
            examples=processed,
            tokens=tokens,
            target_tokens=targets,
            seconds=time.monotonic() - started,
            initial=initial,
            best=best,
            best_step=best_step,
            peak_bytes=torch.cuda.max_memory_allocated(),
            skipped=engine.skipped_steps,
        ),
    )
    if args.port:
        time.sleep(2.5)  # leave the last metrics exposed for a final Prometheus scrape
    print("Selected", best_step, best, "from", steps, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        train(parse_args())
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
