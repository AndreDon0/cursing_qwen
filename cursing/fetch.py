"""Public immutable inputs. Run from repository root with uv run python -m cursing.fetch."""

import argparse
import hashlib
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

RAW = Path("data/raw")
BASE = Path("models/qwen3-4b")
SOURCES = Path("data/sources")
CAP = 70_000_000_000  # additional margin below the 100 GB data cap, including model
CHUNK = 2**20
KAGGLE = {
    "gosu": [("", "gosu.zip", 328351423, "dota2_chat_messages.csv", 818389912)],
    "yasp": [
        ("/chat.csv", "chat.zip", 19279380, "chat.csv", 52701508),
        ("/match.csv", "match.zip", 716041, "match.csv", 2692206),
    ],
}


@dataclass(frozen=True)
class Item:
    source: str
    url: str
    dest: Path
    size: int
    sha256: str | None = None
    git_oid: str | None = None
    member: str | None = None
    expanded: int = 0


def plan():
    for key in ["gosu", "yasp", "klamas", "pikabu", "qwen"]:
        meta = json.loads((SOURCES / f"{key}.json").read_text())
        if key in KAGGLE:
            for suffix, name, size, member, expanded in KAGGLE[key]:
                url = (
                    "https://www.kaggle.com/api/v1/datasets/download/"
                    f"{meta['ref']}{suffix}?datasetVersionNumber={meta['currentVersionNumber']}"
                )
                yield Item(key, url, RAW / key / name, size, member=member, expanded=expanded)
        else:
            model = key == "qwen"
            repo = ("" if model else "datasets/") + meta["id"]
            for entry in meta["files"]:
                filename = entry["file"]
                if filename.endswith(".py"):
                    continue  # never fetch or execute dataset code
                dest = (BASE if model else RAW / key) / filename
                if not dest.resolve().is_relative_to((BASE if model else RAW / key).resolve()):
                    raise ValueError(filename)
                url = f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{filename}"
                yield Item(key, url, dest, entry["size"], entry["sha256"], entry["blobId"])


class Budget:
    """Reserve each HTTP body (including retries) before transferring. One fetch process."""

    def __init__(self, path, limit=CAP):
        self.lock = threading.Lock()
        self.path = path
        self.limit = limit
        self.used = int(path.read_text()) if path.exists() else 0

    def reserve(self, size):
        with self.lock:
            if size < 0 or self.used + size > self.limit:
                raise ValueError("Download budget exceeded")
            self.used += size
            temp = self.path.with_suffix(".tmp")
            temp.write_text(str(self.used))
            temp.replace(self.path)


def verify(item, path, pinned):
    if path.stat().st_size != item.size:
        raise ValueError(f"{path}: wrong size")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    expected = item.sha256 or pinned.get(str(item.dest))
    if expected and digest != expected:
        raise ValueError(f"{path}: SHA-256 mismatch")
    if item.git_oid and not item.sha256:
        if (
            hashlib.sha1(f"blob {item.size}\0".encode() + path.read_bytes()).hexdigest()
            != item.git_oid
        ):
            raise ValueError(f"{path}: Git blob mismatch")
    if item.member:
        with zipfile.ZipFile(path) as z:
            if z.getinfo(item.member).file_size != item.expanded:
                raise ValueError(f"{path}: wrong ZIP member")
            with z.open(item.member) as stream:
                while stream.read(CHUNK):
                    pass  # validates CRC
    return digest


def transfer(item, budget, pinned, offline=False):
    path = item.dest
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        for attempt in range(5):
            offset = part.stat().st_size if part.exists() else 0
            if offset == item.size:
                break
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            try:
                with requests.get(
                    item.url, headers=headers, stream=True, timeout=(15, 100)
                ) as response:
                    response.raise_for_status()
                    if response.status_code == 200:
                        offset = 0
                    elif (
                        response.status_code != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {offset}-{item.size - 1}/{item.size}"
                    ):
                        raise ValueError(f"{path}: invalid range")
                    if (
                        int(response.headers.get("Content-Length", item.size - offset))
                        != item.size - offset
                    ):
                        raise ValueError(f"{path}: unexpected response size")
                    budget.reserve(item.size - offset)
                    with part.open("ab" if offset else "wb") as target:
                        for chunk in response.iter_content(chunk_size=CHUNK):
                            if target.tell() + len(chunk) > item.size:
                                raise ValueError(f"{path}: excess data")
                            target.write(chunk)
                if part.stat().st_size == item.size:
                    break
            except requests.RequestException as error:
                print(
                    path,
                    type(error).__name__,
                    getattr(error.response, "status_code", None),
                    flush=True,
                )
                if attempt == 4:
                    raise RuntimeError(f"Transfer failed: {path}") from None
                time.sleep(2**attempt)
        digest = verify(item, part, pinned)
        part.replace(path)
    else:
        digest = verify(item, path, pinned)
    print(f"verified {path}  {item.size:,} B", flush=True)
    return dict(
        source=item.source,
        path=str(path),
        url=item.url,
        size=item.size,
        sha256=digest,
        acquired_utc=datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["gosu", "yasp", "klamas", "pikabu", "qwen"],
        choices=["gosu", "yasp", "klamas", "pikabu", "qwen"],
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    items = [i for i in plan() if i.source in args.sources]
    size = sum(i.size for i in items)
    if size > CAP:
        raise ValueError(size)
    print(f"{len(items)} files, {size:,} bytes in scope", flush=True)
    if args.plan:
        return
    RAW.mkdir(exist_ok=True, parents=True)
    budget = Budget(RAW / ".reserved")
    manifest = Path("data/manifest.json")
    rows = json.loads(manifest.read_text()) if manifest.exists() else []
    pinned = {r["path"]: r["sha256"] for r in rows}
    previous = {r["path"]: r for r in rows}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(lambda i: transfer(i, budget, pinned, args.verify), items):
            if args.verify and record["sha256"] != pinned.get(record["path"]):
                raise ValueError(f"Unpinned input {record['path']}")
            previous[record["path"]] = record
            if not args.verify:
                tmp = manifest.with_suffix(".tmp")
                tmp.write_text(json.dumps(list(previous.values()), indent=2) + "\n")
                tmp.replace(manifest)


if __name__ == "__main__":
    main()
