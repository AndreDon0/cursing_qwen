"""Portable, allowlisted classroom files. No raw chat, unmasked answers, or weights."""

import hashlib
import html
import json
import re
import shutil
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import mistune
import nbformat
from jinja2 import Environment, FileSystemLoader, select_autoescape

from scripts.archive_files import PROVENANCE, public_files, selection
from scripts.show import build as build_show

OUT = Path("output")
DEMO = Path("demo")
md = mistune.create_markdown(escape=True, plugins=["table"])
env = Environment(loader=FileSystemLoader(DEMO), autoescape=select_autoescape())


def render_notebook():
    notebook = nbformat.read("analysis.ipynb", as_version=4)
    parts = []
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            parts.append(md(cell.source))
            continue
        parts.append(
            f"<details><summary>Расчёт {cell.execution_count}</summary>"
            f"<pre><code>{html.escape(cell.source)}</code></pre></details>"
        )
        for output in cell.outputs:
            if output.output_type == "error":
                raise ValueError("Notebook contains an error")
            if output.output_type == "stream":
                parts.append("<pre>" + html.escape(output.text.strip()) + "</pre>")
            elif "image/png" in output.data:
                headings = re.findall(r"title='([^']+)'", cell.source)
                if "bars(" in cell.source:
                    headings = re.findall(r"^ +\'([^\']+)\',", cell.source, re.M)
                alt = headings[0] if headings else "Сравнение долей сообщений с матом"
                parts.append(
                    f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{output.data["image/png"]}">'
                )
            elif "text/html" in output.data:
                table = re.search(r"<table.*?</table>", output.data["text/html"], re.S).group(0)
                table = table.replace('border="1" ', "")
                table = re.sub(r"(</tr>)<tr>.*?</tr></thead>", r"\1</thead>", table, count=1)
                parts.append(table.replace("&quot;", ""))
            else:
                raise ValueError("Unhandled output")
    return "\n".join(parts)


def fix_links(body, source_dir=""):
    selected, _ = selection()
    rules = {
        "REPORT.md": "report.html",
        "RUNBOOK.md": "runbook.html",
        "DEFENSE.md": "defense.html",
        "analysis.ipynb": "analysis.html",
        "data/README.md": "sources.html",
        "output/demo.html": "demo.html",
        "output/defense.html": "defense.html",
        "output/index.html": "index.html",
        "output/show.html": "show.html",
        "output/pdf/chat-gorit.pdf": "pdf/chat-gorit.pdf",
        "output/pdf/speakers.pdf": "pdf/speakers.pdf",
        "output/grafana.png": "grafana.png",
        "data/probes.tsv": "evidence/data/probes.tsv",
        "data/tone_prompts.txt": "evidence/data/tone_prompts.txt",
        "configs/tones.json": "evidence/configs/tones.json",
        "data/sources/alternatives.json": "evidence/revisions.json",
    }

    def rewrite(m):
        url, label = m.groups()
        path, sep, suffix = url.partition("#")
        uri = urlparse(path)
        key = str(Path(source_dir) / path)
        if uri.scheme in ("https", "http") and uri.hostname != "127.0.0.1":
            out = url
        elif key in rules:
            out = rules[key] + sep + suffix
        elif key.startswith("reports/") and key.endswith("/grafana.png"):
            out = "grafana.png" if key == f"reports/{selected}/grafana.png" else "evidence/" + key
        elif key.endswith(".json") and key.startswith(("reports/", "data/")):
            out = "evidence/" + key
        elif key.endswith("_scores.csv") and key.startswith("reports/"):
            out = "evidence/" + key
        elif key in ("data/sources", "data/sources/"):
            out = "evidence/revisions.json"
        else:
            return label
        return f'<a href="{out}">{label}</a>'

    body = re.sub(r'<a href="([^"]+)">(.*?)</a>', rewrite, body, flags=re.S)

    def responsive_table(match):
        table = match.group(0)
        if source_dir == "data":
            headings = re.findall(r"<th\b[^>]*>(.*?)</th>", table)
            cells = iter(range(len(re.findall(r"<td\b", table))))

            def label(cell):
                heading = headings[next(cells) % len(headings)]
                return f'<td data-heading="{html.escape(heading)}"{cell[1]}>'

            table = re.sub(r"<td\b([^>]*)>", label, table)
            return f'<div class="stack">{table}</div>'
        return f'<div class="scroll" tabindex="0">{table}</div>'

    return re.sub(r"(<table.*?</table>)", responsive_table, body, flags=re.S)


def article(filename, title, content, source_dir=""):
    template = env.get_template("article.html")
    body = fix_links(content, source_dir)
    sections = []

    def heading(match):
        anchor = f"section-{len(sections) + 1}"
        label = re.sub("<[^>]+>", "", match[1])
        sections.append(f'<li><a href="#{anchor}">{label}</a></li>')
        return f'<h2 id="{anchor}">{match[1]}</h2>'

    body = re.sub(r"<h2>(.*?)</h2>", heading, body)
    if sections:
        contents = (
            '<details class="contents"><summary>Содержание</summary><ol>'
            + "".join(sections)
            + "</ol></details>"
        )
        body = body.replace("</h1>", "</h1>" + contents, 1)
    rendered = template.render(title=title, timer=filename == "defense", body=body)
    dest = OUT / f"{filename}.html"
    dest.write_text(rendered)
    return dest


def write_archive(dest, paths, root):
    files = sorted(set(paths))
    temp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for path in files:
            if not path.is_file() or path.is_symlink():
                raise ValueError(path)
            z.write(path, path.relative_to(root))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files):
            raise ValueError("Archive verification failed")
    temp.replace(dest)
    print(dest, len(files), "files", dest.stat().st_size, "bytes")


def main():
    run, sources = selection()
    out = [OUT / "demo.html", OUT / "pdf/chat-gorit.pdf", OUT / "pdf/speakers.pdf", build_show(OUT)]
    for source, file in [
        (DEMO / "portal.html", "index.html"),
        (Path("assets/cover.png"), "cover.png"),
        (Path(f"reports/{run}/grafana.png"), "grafana.png"),
    ]:
        out.append(Path(shutil.copyfile(source, OUT / file)))
    out.extend(
        [
            article("defense", "Текст для трёх выступающих", md(Path("DEFENSE.md").read_text())),
            article("report", "Отчёт", md(Path("REPORT.md").read_text())),
            article(
                "runbook",
                "Команды для исходного проекта",
                "<p><strong>Эти команды относятся к полному проекту на рабочей машине.</strong> "
                "Для показа из архива установка программ не нужна.</p>"
                + md(Path("RUNBOOK.md").read_text()),
            ),
            article("sources", "Источники", md(Path("data/README.md").read_text()), "data"),
            article("analysis", "Анализ данных", render_notebook()),
        ]
    )
    evidence = OUT / "evidence"
    evidence.mkdir(exist_ok=True, parents=True)
    records = evidence / "revisions.json"
    records.write_text(
        json.dumps(
            {f.stem: json.loads(f.read_text()) for f in PROVENANCE},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    out.append(records)
    entries = list(public_files(run, sources))
    for name in sources:
        entries.extend(
            Path(f"runs/{name}") / p
            for p in ["config.json", "best.json", "summary.json", "metrics.jsonl"]
        )
    for f in entries:
        if not f.is_file() or f.resolve() != Path.cwd() / f:
            raise ValueError(f"Unexpected evidence path {f}")
        target = evidence / f
        target.parent.mkdir(exist_ok=True, parents=True)
        out.append(Path(shutil.copyfile(f, target)))
    # Fail closed on unexpected navigation, local paths and embedded machine-specific links.
    for page in [f for f in out if f.suffix == ".html"]:
        source = page.read_text()
        if "/home/" in source or 'href="http://127.0.0.1' in source:
            raise ValueError(f"Local URL in {page}")
        for href in re.findall(r'(?:href|src)="([^"]+)"', source):
            file = href.split("#", 1)[0]
            if file and not file.startswith(("https://", "http://", "data:")):
                if page.parent / file not in out:
                    raise ValueError(f"Missing relative link in {page}: {href}")
    checksum = OUT / "SHA256SUMS"
    checksum.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}\n"
            for p in sorted(out)
        )
    )
    out.append(checksum)
    write_archive(OUT / "defense.zip", out, OUT)


if __name__ == "__main__":
    main()
