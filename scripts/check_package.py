"""Read back the final ZIP in an isolated offline browser at phone and projector sizes."""

import hashlib
import re
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import sync_playwright
from pypdf import PdfReader

from cursing.lexicon import MAT_RE, ROUGH_RE, canonical

CACHE = Path("tmp/portal")


def verify_show(page, root, pdf):
    """Run the entire defense with only the self-contained file available."""
    presentation = root / "show.html"
    with tempfile.TemporaryDirectory(dir="tmp") as workdir:
        single = Path(workdir) / "show.html"
        single.write_bytes(presentation.read_bytes())
        page.goto(single.resolve().as_uri())
        assert page.locator("main#examples").is_hidden()
        assert page.locator("#go, #reveal, #randomize, #tone").count() == 0
        sha = hashlib.sha256((root / "pdf/chat-gorit.pdf").read_bytes()).hexdigest()
        assert page.locator("meta[name=pdf-sha256]").get_attribute("content") == sha
        slides = page.locator("#screens img")
        assert slides.count() == len(pdf.pages) == 12
        for i, original in enumerate(pdf.pages):
            image = slides.nth(i)
            assert image.get_attribute("alt") == " ".join(original.extract_text().split())
            assert image.evaluate("i=>i.naturalWidth===1920 && i.naturalHeight===1080")
        page.screenshot(path=CACHE / "show-opening.png")

        def verify_slide(i):
            assert page.locator("#slide-" + str(i)).is_visible()
            assert page.locator("#screens img:visible").count() == 1
            assert page.locator("#examples").is_hidden()
            assert page.evaluate("document.documentElement.scrollHeight<=innerHeight+1")
            assert page.locator("#place").inner_text() == f"{i} / 12"

        def verify_example(i):
            assert page.locator("#examples").is_visible()
            assert page.locator("#screens").is_hidden()
            assert page.locator("#category").inner_text().endswith("№ " + str(i))
            assert page.locator("#place").inner_text() == f"Демо {i} / 2"
            body = canonical(page.locator("body").inner_text())
            assert not MAT_RE.search(body) and not ROUGH_RE.search(body)

        for i in range(1, 11):
            verify_slide(i)
            page.keyboard.press("ArrowRight")
        verify_example(1)
        page.keyboard.press("ArrowRight")
        verify_example(2)
        page.keyboard.press("ArrowRight")
        verify_slide(11)
        page.keyboard.press("PageDown")
        verify_slide(12)
        page.keyboard.press("PageUp")
        verify_slide(11)
        page.keyboard.press("ArrowLeft")
        verify_example(2)
        page.keyboard.press("ArrowLeft")
        verify_example(1)
        page.locator("#errors").click()
        verify_example(2)
        page.screenshot(path=CACHE / "show-example.png")
        page.keyboard.press("ArrowRight")
        verify_slide(11)
        page.keyboard.press("Home")
        verify_slide(1)
        page.keyboard.press("End")
        verify_slide(12)
        page.goto(single.resolve().as_uri() + "#slide-10")
        page.wait_for_function("!document.getElementById('slide-10').hidden")
        page.mouse.move(640, 707)
        page.locator("#omit").click()
        verify_slide(11)
        page.set_viewport_size({"width": 390, "height": 844})
        page.keyboard.press("Home")
        verify_slide(1)
        page.mouse.move(196, 820)
        page.screenshot(path=CACHE / "show-phone.png")
        page.locator("#forward").click()
        verify_slide(2)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.set_viewport_size({"width": 1280, "height": 720})
        page.keyboard.press("Home")
        if page.evaluate("document.fullscreenEnabled"):
            page.keyboard.press("f")
            page.wait_for_function("document.fullscreenElement!==null", timeout=5000)
            page.keyboard.press("f")
            page.wait_for_function("document.fullscreenElement===null", timeout=5000)
        print("Single-file show passed all slides, both demo cases and keyboard navigation")


def validate(root):
    cards = PdfReader(root / "pdf/speakers.pdf")
    assert len(cards.pages) == 3
    for i, card in enumerate(cards.pages, 1):
        body = canonical(card.extract_text())
        assert f"участник {i}" in body and not MAT_RE.search(body) and not ROUGH_RE.search(body)
        assert card.mediabox.height > card.mediabox.width
    pdf = PdfReader(root / "pdf/chat-gorit.pdf")
    print("PDF pages", len(pdf.pages))
    assert len(pdf.pages) == 12
    for i, slide in enumerate(pdf.pages, 1):
        content = canonical(slide.extract_text())
        assert len(content) > 80 and not MAT_RE.search(content) and not ROUGH_RE.search(content), i
        assert slide.mediabox.width / slide.mediabox.height == 16 / 9
        if i > 1:
            assert f"{i:02}" in content
    with sync_playwright() as session:
        browser = session.chromium.launch(headless=True, channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 720}, offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url) if r.url.startswith("http") else None)
        verify_show(page, root, pdf)
        for file in ("index", "report", "defense", "sources", "analysis", "runbook", "demo"):
            if file == "defense":
                page.clock.install()
            page.goto((root / f"{file}.html").resolve().as_uri())
            body = page.locator("body").inner_text()
            assert (
                len(body) > 150
                and not MAT_RE.search(canonical(body))
                and not ROUGH_RE.search(canonical(body))
            ), file
            page.evaluate("document.fonts.ready")
            imgs = page.locator("img")
            assert imgs.evaluate_all("a=>a.every(i=>i.complete && i.naturalWidth>0)"), file
            if file == "analysis":
                assert imgs.count() == 5 and page.locator("details").count() >= 10
                cell = page.locator("details:not(.contents)").first
                cell.locator("summary").click()
                assert cell.locator("pre").is_visible()
                cell.locator("summary").click()
            if file not in ("index", "demo"):
                page.locator(".contents summary").click()
                links = page.locator(".contents a")
                assert links.count() == page.locator("main h2").count()
                assert links.evaluate_all("a=>a.every(i=>document.querySelector(i.hash))")
                page.locator(".contents summary").click()
            if file == "defense":
                assert page.locator(".practice").count() == 3
                page.locator("#start").click()
                page.clock.fast_forward(1200)
                page.wait_for_function(
                    "document.getElementById('clock').textContent!=='00:00'", timeout=3000
                )
                page.locator("#start").click()
                assert page.locator("#start").inner_text() == "Продолжить"
                for i, label in enumerate(["Слайд 1", "Слайд 5", "Слайд 9"]):
                    page.locator(".practice").nth(i).click()
                    assert page.locator("#cue").inner_text() == f"Участник {i + 1} · {label}"
                page.clock.fast_forward(92000)
                assert "Демонстрация" in page.locator("#cue").inner_text()
                page.locator("#cue").click()
                assert 75 < page.locator("main h3").nth(10).bounding_box()["y"] < 125
                page.clock.fast_forward(34000)
                assert "Слайд 11" in page.locator("#cue").inner_text()
                page.clock.fast_forward(60000)
                assert page.locator("#clock").get_attribute("class") == "amber"
                assert "Запас" in page.locator("#cue").inner_text()
                page.clock.fast_forward(45000)
                assert page.locator("#clock").get_attribute("class") == "red"
                assert page.locator("#cue").inner_text() == "Время вышло"
                page.locator("#restart").click()
                assert page.locator("#clock").inner_text() == "00:00"
                page.evaluate("window.scrollTo(0,0)")
            for w, h in [(1280, 720), (390, 844)]:
                page.set_viewport_size({"width": w, "height": h})
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (
                    file,
                    w,
                )
                if file == "index" and w > 1000:
                    assert page.evaluate(
                        "document.documentElement.scrollHeight <= window.innerHeight+1"
                    )
                if file == "sources" and w < 500:
                    assert page.locator(".stack td").evaluate_all(
                        "cells=>cells.every(c=>c.dataset.heading && c.clientWidth<=innerWidth)"
                    )
                if file != "demo":
                    page.screenshot(path=CACHE / f"{file}-{w}.png", full_page=file == "index")
            page.set_viewport_size({"width": 1280, "height": 720})
            print(file, len(body), "characters", imgs.count(), "images")
        assert not errors, errors[:5]
        browser.close()


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir="tmp") as workdir:
        root = Path(workdir)
        with zipfile.ZipFile("output/defense.zip") as z:
            assert not z.testzip()
            for name in z.namelist():
                assert (root / name).resolve().is_relative_to(root.resolve())
                assert not re.search(
                    r"(^|/)(raw|processed|adapter|models?|README\.md|AGENTS\.md|knowledge)(/|$)",
                    name,
                )
                assert not name.endswith((".parquet", ".pt", ".safetensors"))
            z.extractall(root)
        paths = set()
        for row in (root / "SHA256SUMS").read_text().splitlines():
            sha, name = row.split("  ", 1)
            assert sha == hashlib.sha256((root / name).read_bytes()).hexdigest()
            paths.add(name)
        assert paths | {"SHA256SUMS"} == set(z.namelist())
        validate(root)


if __name__ == "__main__":
    main()
