"""Build a self-contained, projector-friendly copy of the exact slides and masked replay."""

import hashlib
import re
import struct
import subprocess
import tempfile
from base64 import b64encode
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from pypdf import PdfReader


def build(folder=Path("output")):
    pdf = folder / "pdf/chat-gorit.pdf"
    original = PdfReader(pdf)
    if len(original.pages) != 12:
        raise ValueError("Check demo timing before modifying the deck length")
    slides = []
    with tempfile.TemporaryDirectory() as work:
        prefix = Path(work) / "page"
        subprocess.run(["pdftoppm", "-scale-to", "1920", "-png", pdf, prefix], check=True)
        paths = sorted(Path(work).glob("page-*.png"))
        for i, (page, path) in enumerate(zip(original.pages, paths, strict=True), 1):
            image = path.read_bytes()
            assert struct.unpack(">II", image[16:24]) == (1920, 1080)
            slides.append(
                dict(
                    number=i,
                    text=" ".join(page.extract_text().split()),
                    png=b64encode(image).decode("ascii"),
                )
            )
    env = Environment(loader=FileSystemLoader("demo"), autoescape=select_autoescape())
    markup = env.get_template("show.html").render(slides=slides)
    masked = (folder / "demo.html").read_text()
    if 'id="reveal"' in masked or "const live=false;" not in masked:
        raise ValueError("Only a masked, static comparison can be projected")
    masked = re.sub("<title>.*?</title>", "<title>Чат горит · Показ</title>", masked)
    masked = masked.replace('<html lang="ru">', '<html lang="ru" data-talk>', 1)
    masked = masked.replace("<main>", '<main id="examples" hidden>', 1)
    css, body = markup.split("<!-- slides -->", 1)
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    masked = masked.replace("</head>", f'<meta name="pdf-sha256" content="{digest}">{css}</head>')
    content = masked.replace("</body>", body + "</body>")
    target = folder / "show.html"
    target.write_text(content)
    print(target, "12 slides and 60 masked comparisons,", target.stat().st_size, "bytes")
    return target


if __name__ == "__main__":
    build()
