"""Pack only reproducible project sources and the static, verified run snapshot."""

import hashlib
import zipfile
from pathlib import Path

from scripts.archive_files import PROVENANCE, public_files, selection
from scripts.verify_snapshot import verify

OUT = Path("output")
TECH = OUT / "project.zip"
ROOT_FILES = [
    "README.md",
    "REPORT.md",
    "Task.md",
    "DEFENSE.md",
    "MODEL.md",
    "RUNBOOK.md",
    ".gitignore",
    ".python-version",
    "analysis.ipynb",
    "pyproject.toml",
    "uv.lock",
    "assets/README.md",
    "assets/cover.png",
    "data/README.md",
    "configs/first_teacher.txt",
    "configs/selected.txt",
    "configs/zero2.json",
]
PATTERNS = [
    "cursing/*.py",
    "scripts/*.py",
    "scripts/*.sh",
    "tests/test_*.py",
    "demo/*.html",
    "monitoring/*.py",
    "monitoring/*.sh",
    "monitoring/*.ini",
    "monitoring/*.yml",
    "monitoring/provisioning/*/*.yml",
]


def paths():
    selected, models = selection()
    files = set(map(Path, ROOT_FILES))
    files.update(PROVENANCE)
    files.add(Path(f"reports/{selected}/grafana.png"))
    files.update(Path(f"monitoring/dashboards/{n}.json") for n in ["training", *models])
    for path in public_files(selected, models):
        if (OUT / "evidence" / path).read_bytes() != path.read_bytes():
            raise ValueError(f"{path} changed. Rebuild the classroom archive before release.")
        files.add(path)
    for pattern in PATTERNS:
        hits = list(Path().glob(pattern))
        if not hits:
            raise RuntimeError(f"No inputs for {pattern}")
        files.update(hits)
    manifest = OUT / "SHA256SUMS"
    files.add(manifest)
    files.update(OUT / row.split("  ", 1)[1] for row in manifest.read_text().splitlines())
    return sorted(files)


def main():
    verify(OUT)
    checks = []
    temp = TECH.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as z:
        for path in paths():
            if not path.is_file() or path.is_symlink() or path.resolve() != Path.cwd() / path:
                raise ValueError(f"Unexpected path {path}")
            data = path.read_bytes()
            if path.name == "README.md" and path.parent == Path("."):
                data = data.split("Исходное задание автора".encode())[0].rstrip() + b"\n"
                data = data.replace(
                    "[адаптером](runs/dota/adapter)".encode(), b"`runs/dota/adapter`"
                )
            checks.append(f"{hashlib.sha256(data).hexdigest()}  {path}\n")
            info = zipfile.ZipInfo.from_file(path, str(path))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data, compresslevel=8)
        z.writestr("SHA256SUMS", "".join(checks))
    with zipfile.ZipFile(temp) as z:
        assert not z.testzip() and len(z.namelist()) == len(checks) + 1
    temp.replace(TECH)
    print(TECH, len(checks) + 1, "files", TECH.stat().st_size, "B")
    (OUT / "archives.sha256").write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            for path in (OUT / "defense.zip", TECH)
            if path.is_file()
        )
    )


if __name__ == "__main__":
    main()
