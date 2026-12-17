"""Optional, local blind assessment of the 120 probe replies. No changes to the AI audit."""

import argparse
import hashlib
import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from cursing.blind import MODES, REVIEWERS, batch, shuffle, summarize

VERSION = "meaning-v1"


def task(items, reviewer):
    """Only unedited author prompts and generated replies are visible, in the chosen order."""
    if reviewer not in REVIEWERS:
        raise ValueError("Unknown reviewer code")
    pairs = [[r["prompt"], r["output"]] for r in shuffle(items, reviewer)]
    content = json.dumps([VERSION, reviewer, pairs], ensure_ascii=False, separators=(",", ":"))
    return pairs, hashlib.sha256(content.encode()).hexdigest()


def render(items, reviewer):
    pairs, code = task(items, reviewer)
    env = Environment(loader=FileSystemLoader("demo"), autoescape=select_autoescape())
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
    return env.get_template("review.html").render(
        pairs=pairs, reviewer=reviewer, code=code, version=VERSION
    )


def parse(items, reviewer, record):
    _, code = task(items, reviewer)
    if not isinstance(record, dict) or set(record) != {"version", "reviewer", "code", "votes"}:
        raise ValueError("Expected an exported review file")
    if record["version"] != VERSION or record["reviewer"] != reviewer or record["code"] != code:
        raise ValueError(f"Wrong form, order or response version for {reviewer}")
    labels = record["votes"]
    if not isinstance(labels, str) or len(labels) != len(items) or set(labels) - set("GUB"):
        raise ValueError(f"Expected {len(items)} completed G/U/B judgments for {reviewer}")
    return {r["key"]: v for r, v in zip(shuffle(items, reviewer), labels, strict=True)}


def score(items, digest, files):
    votes = {
        tag: parse(items, tag, json.loads(path.read_text()))
        for tag, path in zip(REVIEWERS, files, strict=True)
    }
    return dict(
        version=VERSION,
        sha256=digest,
        counts={
            name: summarize([r for r in items if name == "all" or r["mode"] == name], votes)
            for name in (*MODES, "all")
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--make", action="store_true", help="Build two private, offline forms")
    action.add_argument("--score", type=Path, nargs=2, metavar=("A", "B"))
    args = parser.parse_args()
    run = Path("configs/selected.txt").read_text().strip()
    items, digest = batch(run)
    if args.make:
        folder = Path("runs") / run / "review"
        folder.mkdir(exist_ok=True, mode=0o700)
        for tag in REVIEWERS:
            path = folder / f"{tag}.html"
            path.write_text(render(items, tag))
            path.chmod(0o600)
            print("Private form, explicit language:", path)
    else:
        print(json.dumps(score(items, digest, args.score), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
