"""One A4 sheet per speaker. Use the same spoken text as the rehearsal timer."""

import re
from pathlib import Path

from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

from scripts.slides import GRAY, GREEN, INK, LINE, width
from scripts.timing import check_speech

W, H = A4
L, R = 43, W - 43
NOTES = [
    "Проверьте HDMI. Откройте show.html, нажмите F для полного экрана и листайте вправо.",
    "На слайде 8 покажите, что вход справа, а ответ игрока слева.",
    "Если к 7:15 не начали показ, переходите к слайду 11. Лимит выступления 9 минут.",
]
TARGET = Path("output/pdf/speakers.pdf")


def sections(part):
    head, *cues = part.strip().split("### ")
    speaker, name = head.strip().split(". ", 1)
    groups = []
    for cue in cues:
        line, body = cue.split("\n", 1)
        title, times = line.strip().split(" · ")
        paragraphs = []
        for paragraph in body.strip().split("\n\n"):
            paragraph = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", paragraph)
            action = paragraph.startswith("> ")
            paragraphs.append((action, paragraph.removeprefix("> ").strip()))
        groups.append((title, times, paragraphs))
    return speaker, name, groups


def line(canvas, x, y, text, face, size, color, available, right=False):
    assert width(text, size, face) <= available + 0.1, text
    assert 20 < y < H - 20
    if canvas is not None:
        canvas.setFillColor(HexColor(color))
        canvas.setFont(face, size)
        (canvas.drawRightString if right else canvas.drawString)(x, H - y, text)


def flow(canvas, groups, size):
    y = 93
    for title, times, paragraphs in groups:
        y += 20
        line(canvas, L, y, title, "Bold", size + 1.5, GREEN, R - L - 100)
        line(canvas, R, y, times, "Bold", size, GREEN, 96, True)
        y += 5
        for action, text in paragraphs:
            f, s, c = ("Italic", size - 1, GRAY) if action else ("Body", size, INK)
            x = L + 12 if action else L
            for substring in simpleSplit(text, f, s, R - x):
                y += s * 1.22
                line(canvas, x, y, substring, f, s, c, R - x)
            y += 4
        y += 3
    return y


def main():
    check_speech()
    source = Path("DEFENSE.md").read_text().split("## Перед защитой", 1)[0].strip()
    parts = source.split("## Участник ")[1:]
    assert len(parts) == 3
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(TARGET), A4, pageCompression=1, lang="ru")
    canvas.setTitle("Чат горит. Текст для трёх выступающих")
    canvas.setAuthor("Учебный проект «Чат горит»")
    canvas.setCreator("Чат горит")
    for i, part in enumerate(parts):
        speaker, name, groups = sections("Участник " + part)
        times = groups[0][1].split("–")[0] + "–" + groups[-1][1].split("–")[1]
        canvas.bookmarkPage(f"p{i + 1}")
        canvas.addOutlineEntry(speaker, f"p{i + 1}")
        line(canvas, L, 44, "ЧАТ ГОРИТ    /    " + speaker.upper(), "Bold", 12, GREEN, R - L - 120)
        line(canvas, R, 44, times, "Bold", 15, INK, 115, True)
        line(canvas, L, 77, name, "Bold", 23, INK, R - L)
        canvas.setStrokeColor(HexColor(LINE))
        canvas.setLineWidth(0.7)
        for y in [90, H - 65]:
            canvas.line(L, H - y, R, H - y)
        for half in range(31, 23, -1):
            try:
                if flow(None, groups, half / 2) < H - 75:
                    break
            except AssertionError:
                continue
        else:
            raise ValueError(f"{speaker}: text does not fit")
        end = flow(canvas, groups, half / 2)
        print(speaker, "font", half / 2, "end", round(end))
        line(canvas, L, H - 41, NOTES[i], "Body", 11.5, GRAY, R - L - 42)
        line(canvas, R, H - 41, f"{i + 1} / 3", "Bold", 11.5, GREEN, 40, True)
        canvas.showPage()
    canvas.save()
    pdf = PdfReader(TARGET)
    assert len(pdf.pages) == 3
    for i, part in enumerate(parts):
        output = " ".join(pdf.pages[i].extract_text().split())
        for line_text in part.splitlines()[1:]:
            if line_text.strip() and not line_text.startswith((">", "#")):
                assert " ".join(line_text.split()) in output, line_text


if __name__ == "__main__":
    main()
