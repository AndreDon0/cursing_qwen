"""Extract and test the code archive with the current uv environment, no data, no GPU."""

import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from scripts.verify_snapshot import verify_hashes


def main():
    repo = Path.cwd()
    if Path(sys.prefix) != repo / ".venv":
        raise RuntimeError("Run via uv run --no-sync from project root")
    tmp = repo / "tmp"
    tmp.mkdir(exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", UV_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        root = Path(scratch)
        with zipfile.ZipFile("output/project.zip") as z:
            assert z.testzip() is None
            for name in z.namelist():
                assert (root / name).resolve().is_relative_to(root.resolve())
                assert not name.startswith(
                    (
                        "runs/",
                        "models/",
                        "data/raw/",
                        "data/processed/",
                        ".monitor/",
                        "knowledge/",
                        "tmp/",
                        ".venv/",
                    )
                )
                assert not name.endswith(
                    (".parquet", ".safetensors", ".zip", ".pt", ".pyc", "BRIEF.md", "AGENTS.md")
                )
            z.extractall(root)
            assert verify_hashes(root) == len(z.namelist()) - 1
        for path in [*root.glob("*.md"), root / "data/README.md", root / "assets/README.md"]:
            for link in re.findall(r"\]\(([^ )]+)\)", path.read_text()):
                if link.startswith(("https://", "http://", "#")):
                    continue
                dest = path.parent / link.partition("#")[0]
                assert dest.exists() and dest.resolve().is_relative_to(root), (path, link)
        print("Source checksums, file inclusion and relative Markdown links passed.", flush=True)
        for args in [
            ["uv", "lock", "--check", "--offline"],
            [sys.executable, "-m", "cursing.fetch", "--plan"],
            [sys.executable, "-m", "scripts.verify_snapshot"],
            [sys.executable, "-m", "scripts.timing"],
            [sys.executable, "-m", "pytest", "-q"],
        ]:
            subprocess.run(args, cwd=root, check=True, env=env, timeout=160)
        assert not any(
            (root / name).exists() for name in ["data/raw", "data/processed", "models", "runs"]
        )
        print(
            "Verified an extracted copy using the existing .venv, without weights or chat messages."
        )


if __name__ == "__main__":
    main()
