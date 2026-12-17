"""Check the volunteer workflow end to end using only fictional fixtures."""

import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from cursing.human import parse, render, score, task


def main():
    fake = [
        dict(
            key=f"{mode}-{i:02d}",
            mode=mode,
            prompt=f"Мана закончилась на {i} минуте",
            output=f"Тестовый ответ № {i} от {j}.",
            mat=False,
            joint=False,
            topic=True,
        )
        for j, mode in enumerate(("base", "lora"))
        for i in range(1, 61)
    ]
    Path("tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="tmp") as workdir, sync_playwright() as session:
        browser = session.chromium.launch(headless=True, channel="chrome")
        errors, paths = [], []
        for tag in ("a", "b"):
            src = Path(workdir) / (tag + ".html")
            src.write_text(render(fake, tag))
            view = {"width": 1280, "height": 720} if tag == "a" else {"width": 390, "height": 844}
            page = browser.new_page(viewport=view, offline=True, accept_downloads=True)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("request", lambda r: errors.append(r.url) if r.url.startswith("http") else None)
            page.goto(src.resolve().as_uri())
            assert not page.locator("#work").is_visible()
            assert "Тестовый ответ" not in page.locator("body").inner_text()
            page.locator("#start").click()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.screenshot(path=f"tmp/test-form-{tag}.png", full_page=True)
            expected, _ = task(fake, tag)
            page.keyboard.press("2")
            page.keyboard.press("ArrowLeft")
            assert page.locator("button[aria-pressed=true]").get_attribute("data-grade") == "U"
            page.locator("#help").click()
            assert "Тестовый ответ" not in page.locator("body").inner_text()
            page.locator("#start").click()
            for i, (prompt, answer) in enumerate(expected):
                assert page.locator("#question").text_content() == prompt
                assert page.locator("#reply").text_content() == answer
                page.keyboard.press(str(i % 3 + 1))
            page.locator("#revise").click()
            page.locator("#resume").click()
            with page.expect_download() as downloaded:
                page.locator("#save").click()
            path = Path(workdir) / downloaded.value.suggested_filename
            downloaded.value.save_as(path)
            record = json.loads(path.read_text())
            assert record["votes"] == "GUB" * 40 and len(parse(fake, tag, record)) == 120
            paths.append(path)
            page.close()
        browser.close()
        assert not errors, errors[:2]
        assert score(fake, "example", paths)["counts"]["all"]["n"] == 120
    print("Both private forms passed a synthetic offline test. No judgments kept.")


if __name__ == "__main__":
    main()
