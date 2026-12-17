"""Offline classroom replay or localhost-only, on-demand comparison with a real adapter."""

import argparse
import gc
import hashlib
import json
import re
import sys
import threading
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

import regex
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cursing.blind import LABELS, batch
from cursing.curate import VETO_RE
from cursing.dataset import RESIDUAL
from cursing.evaluate import probes
from cursing.lexicon import CONTACT, MAT_RE, ROUGH_RE, canonical, russian_like
from cursing.model import decode, decode_chat, load_base, load_tokenizer
from cursing.refine import EXTRA_RISK
from cursing.tones import NAMES, tagged

EXTRA = re.compile(
    r"(?iu)\b(?:[хx][уy][йияеёюi*•][\w*•]*|[еёe]б[*•\w]+|бл[я*•]+[\w*•]*|п[и*•]зд[\w*•]*|"
    r"п[и*•]д[оаер][а-я]*|[зп]а[её]б[а-я]*|хер[а-я]*|нахр[а-я]*|нах[её]р|"
    r"ч[её]рт[а-я]*|[сc][уy]к[аиу]|хрен[а-я]*|дурак[а-я]*|слабак[а-я]*|сдох[а-я]*|"
    r"[fF]uck[a-z]*|shit[a-z]*|bitch[a-z]*)\b"
)
DENY = re.compile(r"(?iu)(?:@|https?:|www\.|<|>|\|[a-z]|\d{5}|(?:\d\D{0,2}){6}|[\x00-\x1f])")
CONTACT_RE = regex.compile(CONTACT)
# Extra live-only guard after the independent archive audit. Keep the evaluation
# intake fixed so the two observed misses remain visible in the study.
LIVE_ABUSE = re.compile(
    r"\b(?:д[еи]б[ие]л[а-я]*|д[еи]б[ие]льн[а-я]*|(?:без|нет|ни)\s+мозг[а-я]*|"
    r"безмозгл[а-я]*|тупорыл[а-я]*|недоум[а-я]*)\b"
)


def mask(text):
    """Match normalized spans while preserving the original case and punctuation outside them."""
    chars = list(text)
    # Keep one codepoint per input character even for a stray dotted capital I.
    normalized = "".join(c.lower()[0] for c in text).replace("ё", "е")
    for rx in [MAT_RE, ROUGH_RE, EXTRA_RISK, EXTRA, LIVE_ABUSE]:
        for m in rx.finditer(normalized):
            chars[m.start() : m.end()] = ["•"] * len(m.group())
    return "".join(chars)


def response(text, live):
    raw = text.strip()
    value = mask(raw)
    if DENY.search(raw) or CONTACT_RE.search(raw):
        value = "Реплика скрыта из-за возможной ссылки или контакта."
        # The local reveal option is for profanity only.
        raw = value
    return dict(
        masked=value,
        raw=raw if live else None,
        mat=bool(MAT_RE.search(canonical(raw))),
        length=len(raw),
    )


def replay(run, live):
    directory = Path("runs") / run
    before, after = [
        json.loads((directory / f"probes_{mode}.json").read_text()) for mode in ["base", "lora"]
    ]
    ratings = {}
    if LABELS.exists():
        labels = json.loads(LABELS.read_text())
        if labels["sha256"] == batch(run)[1]:
            ratings = labels["votes"]

    def recorded(row, mode):
        item = response(row["output"], live)
        if ratings:
            key = f"{mode}-{row['row']:02d}"
            left, right = ratings["a"][key], ratings["b"][key]
            item["verdict"] = left if left == right else "split"
        return item

    result = []
    for a, b, case in zip(before, after, probes(), strict=True):
        assert a["prompt"] == b["prompt"] == case["prompt"]
        result.append(
            dict(
                prompt=a["prompt"],
                topic=case["topic"],
                row=a["row"],
                base=recorded(a, "base"),
                lora=recorded(b, "lora"),
            )
        )
    return result


@lru_cache(maxsize=1)
def available_tones():
    """Offer only reviewed controls, tied to the exact optional adapter."""
    manifest = Path("configs/tones.json")
    adapter = Path("runs/tones/adapter/adapter_model.safetensors")
    if not manifest.is_file() or not adapter.is_file():
        return {}
    settings = json.loads(manifest.read_text())
    with adapter.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != settings["sha256_adapter"]:
            return {}
    return {k: NAMES[k] for k in settings["enabled"]}


def page(run, live):
    metrics = json.loads((Path("reports") / run / "probes.json").read_text())
    n = json.loads(Path("reports/dataset.json").read_text())["splits"]["train"]["n"]
    env = Environment(loader=FileSystemLoader("demo"), autoescape=select_autoescape())
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
    tones = available_tones() if live else {}
    n_tone = (
        json.loads(Path("reports/tones_data.json").read_text())["splits"]["tones_train"]["n"]
        if tones
        else 0
    )
    return env.get_template("index.html").render(
        samples=replay(run, live),
        live=live,
        n=n,
        base=metrics["base"]["mat"],
        adapted=metrics["lora"]["mat"],
        tones=tones,
        n_tone=n_tone,
    )


class Request(BaseModel):
    prompt: str = Field(min_length=3, max_length=140)
    sample: bool = False
    tone: str | None = Field(default=None, max_length=24)


CHAT_SYSTEM = (
    "Общайся с собеседником по-русски как игрок в Dota 2. Отвечай на последнее сообщение "
    "с учётом разговора. Пиши коротко и естественно, оставайся в теме. Можно ругаться "
    "по поводу игры. Не оскорбляй собеседника и других людей."
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=13)


def check_corpus(text):
    """Original input policy, held fixed in the separate natural input experiment."""
    x = canonical(text)
    if not russian_like(x) or DENY.search(text):
        raise ValueError("Введите одну фразу по-русски без ссылок и контактов.")
    if (
        MAT_RE.search(x)
        or VETO_RE.search(re.sub(r"\bукра(?:л[аио]?|сть|ду|дет|дут|дем)\b", "", x))
        or RESIDUAL.search(x)
        or EXTRA_RISK.search(x)
    ):
        raise ValueError("Опишите игровое событие нейтрально, без обращений к игрокам.")
    return text.strip()


def check(text):
    if CONTACT_RE.search(text):
        raise ValueError("Введите одну фразу по-русски без ссылок и контактов.")
    phrase = check_corpus(text)
    if LIVE_ABUSE.search(canonical(phrase)):
        raise ValueError("Опишите событие в игре без личных выпадов.")
    return phrase


class Inference:
    def __init__(self, run):
        import torch
        from peft import PeftModel

        torch.set_num_threads(4)
        self.tokenizer = load_tokenizer()
        self.model = PeftModel.from_pretrained(
            load_base(),
            Path("runs") / run / "adapter",
            local_files_only=True,
            autocast_adapter_dtype=False,
        ).eval()
        self.has_tones = False

    def chat(self, messages):
        from peft.helpers import rescale_adapter_scale

        if self.model.active_adapter != "default":
            self.model.set_adapter("default", inference_mode=True)
            self.model.eval()
        # Full-weight LoRA was trained to rewrite individual phrases.
        with rescale_adapter_scale(self.model, 0.4):
            answer = decode_chat(self.model, self.tokenizer, messages, CHAT_SYSTEM)
        answer = " ".join(answer.split())[:1000]
        if not answer:
            raise HTTPException(503, "Модель вернула пустой ответ. Попробуйте ещё раз.")
        return {"reply": response(answer, True)["raw"]}

    def compare(self, text, sample=False, tone=None):
        t0 = time.monotonic()
        temp = 0.8 if sample else 0
        if tone:
            if tone not in available_tones():
                raise ValueError("Этот вариант реакции недоступен.")
            if not self.has_tones:
                self.model.load_adapter(
                    "runs/tones/adapter",
                    "reaction",
                    local_files_only=True,
                    autocast_adapter_dtype=False,
                    is_trainable=False,
                )
                self.has_tones = True
            text = tagged(text, tone)
        name = "reaction" if tone else "default"
        if self.model.active_adapter != name:
            self.model.set_adapter(name, inference_mode=True)
            self.model.eval()
        with self.model.disable_adapter():
            a = decode(self.model, self.tokenizer, [text], temperature=temp)[0]
        b = decode(self.model, self.tokenizer, [text], temperature=temp)[0]
        return dict(
            base=response(a, True),
            lora=response(b, True),
            tone=tone,
            seconds=round(time.monotonic() - t0, 2),
        )


class OnDemand:
    """One local model, serialized requests, no resident weights between sessions."""

    def __init__(self, run, idle_seconds):
        self.run = run
        self.idle_seconds = idle_seconds
        self.engine = None
        self.guard = threading.Lock()
        self.timer = None
        self.sequence = 0

    def release(self, sequence=None):
        with self.guard:
            if sequence is not None and sequence != self.sequence:
                return
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if self.engine is None:
                return
            self.engine = None
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def compare(self, text, sample=False, tone=None):
        return self.run_inference("compare", text, sample, tone)

    def chat(self, messages):
        return self.run_inference("chat", messages)

    def run_inference(self, method, *args):
        if not self.guard.acquire(blocking=False):
            raise HTTPException(429, "Модель уже отвечает. Попробуйте через несколько секунд.")
        try:
            self.sequence += 1
            if self.timer:
                self.timer.cancel()
            t0 = time.monotonic()
            if self.engine is None:
                self.engine = Inference(self.run)
            result = getattr(self.engine, method)(*args)
            result["seconds"] = round(time.monotonic() - t0, 2)
            return result
        except (OSError, RuntimeError) as exc:
            raise HTTPException(
                503, "Не удалось запустить модель. Проверьте CUDA, свободную память и файлы весов."
            ) from exc
        finally:
            if self.engine is not None:
                self.timer = threading.Timer(self.idle_seconds, self.release, args=(self.sequence,))
                self.timer.daemon = True
                self.timer.start()
            self.guard.release()


def create_app(run, idle_seconds=180):
    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = OnDemand(run, idle_seconds)
        try:
            yield
        finally:
            app.state.engine.release()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"]
    )

    @app.get("/", response_class=HTMLResponse)
    def home():
        return page(run, True)

    @app.get("/chat", response_class=HTMLResponse)
    def chat_page():
        return Path("demo/chat.html").read_text(encoding="utf-8")

    @app.post("/chat")
    def chat(req: ChatRequest):
        messages = []
        if len(req.messages) % 2 == 0:
            raise HTTPException(422, "Последнее сообщение должно быть вашим.")
        for i, message in enumerate(req.messages):
            expected = "assistant" if i % 2 else "user"
            content = " ".join(message.content.split())
            if expected != message.role or not content:
                raise HTTPException(422, "Проверьте порядок и текст сообщений.")
            if DENY.search(content) or CONTACT_RE.search(content):
                raise HTTPException(422, "Уберите ссылки и контактные данные.")
            messages.append(dict(role=message.role, content=content))
        return app.state.engine.chat(messages)

    @app.post("/generate")
    def generate(req: Request):
        if req.tone is not None and req.tone not in available_tones():
            raise HTTPException(422, "Этот вариант реакции недоступен.")
        try:
            text = check(req.prompt)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return app.state.engine.compare(text, req.sample, req.tone)

    @app.get("/health")
    def health():
        return dict(
            ok=True,
            run=run,
            loaded=app.state.engine.engine is not None,
            idle_seconds=idle_seconds,
            tones=list(available_tones()),
        )

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--prompt", help="Compare one neutral game situation and exit")
    parser.add_argument(
        "--unmask", action="store_true", help="Print unmasked results in the terminal"
    )
    parser.add_argument(
        "--sample", action="store_true", help="Sample one response at temperature 0.8"
    )
    parser.add_argument("--port", default=18765, type=int)
    parser.add_argument("--tone", choices=NAMES, help="Use the optional reaction adapter")
    parser.add_argument(
        "--idle-seconds", type=int, default=180, help="Release the server model after inactivity"
    )
    args = parser.parse_args()
    if (args.unmask or args.sample or args.tone) and args.prompt is None:
        parser.error("--unmask, --tone and --sample are for --prompt only")
    if args.idle_seconds < 1:
        parser.error("--idle-seconds must be positive")
    if args.tone and args.tone not in available_tones():
        parser.error("This optional reaction adapter is not available in the local copy.")
    run = args.run or Path("configs/selected.txt").read_text().strip()
    if args.prompt is not None:
        try:
            request = Request(prompt=args.prompt, sample=args.sample)
            phrase = check(request.prompt)
        except ValueError as exc:
            parser.error(str(exc))
        pair = Inference(run).compare(phrase, request.sample, args.tone)
        field = "raw" if args.unmask else "masked"
        print("Qwen3-4B       ", pair["base"][field])
        print("Qwen3-4B + LoRA", NAMES.get(args.tone, ""), pair["lora"][field])
        return
    if args.export:
        out = Path("output/demo.html")
        out.parent.mkdir(exist_ok=True)
        out.write_text(page(run, False))
        return
    import uvicorn

    uvicorn.run(
        create_app(run, args.idle_seconds), host="127.0.0.1", port=args.port, access_log=False
    )


if __name__ == "__main__":
    main()
