"""Verify offline replay, responsive layout and real GPU generation without external requests."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

from cursing.demo import available_tones, mask, replay
from cursing.tones_eval import evaluate_one

CAPTURE = Path("tmp/demo")
DESKTOP = {"width": 1280, "height": 720}
MOBILE = {"width": 390, "height": 844}


def check_width(page):
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    return page.evaluate("document.documentElement.scrollHeight")


def verify_offline(page, url, rows):
    page.goto(url)
    assert page.locator("#go, #reveal, #randomize, #tone").count() == 0
    assert page.locator("#topic option").count() == 7
    assert page.locator("body").inner_text() == mask(page.locator("body").inner_text())
    page.screenshot(path=CAPTURE / "projector.png", full_page=True)
    heights = []
    for case in rows:
        assert page.locator("#prompt").inner_text() == case["prompt"]
        for mode in ("base", "lora"):
            answer = page.locator("#" + mode).inner_text()
            assert answer == case[mode]["masked"] and answer == mask(answer)
            assert (
                page.locator("#" + mode + "Stat").get_attribute("data-verdict")
                == case[mode]["verdict"]
            )
        heights.append(check_width(page))
        page.keyboard.press("ArrowRight")
    assert page.locator("#prompt").inner_text() == rows[0]["prompt"]
    print("All recorded answers passed. Largest page height at 1280 x 720:", max(heights))
    page.get_by_role("button", name="Назад").click()
    assert page.locator("#prompt").inner_text() == rows[-1]["prompt"]
    page.locator("#topic").select_option(index=2)
    assert page.locator("#index").inner_text() == "01 / 10"
    page.get_by_role("button", name="Случайный").click()
    assert page.locator("#index").inner_text() != "01 / 10"
    page.locator("#errors").click()
    assert page.locator("#index").inner_text() == "01 / 03"
    for row in [2, 13, 44]:
        assert page.locator("#prompt").inner_text() == rows[row - 1]["prompt"]
        page.keyboard.press("ArrowRight")
    page.screenshot(path=CAPTURE / "errors.png", full_page=True)
    page.locator("#errors").click()
    assert page.locator("#index").inner_text() == "01 / 60"
    page.goto(url + "#34")
    page.wait_for_function("document.getElementById('category').innerText.includes('34')")
    assert page.locator("#prompt").inner_text() == rows[33]["prompt"]
    page.set_viewport_size({"width": 1920, "height": 1080})
    page.goto(url + "#1")
    page.wait_for_function("document.getElementById('category').innerText.endsWith(' 1')")
    check_width(page)
    page.screenshot(path=CAPTURE / "desktop.png", full_page=True)
    page.set_viewport_size(MOBILE)
    page.screenshot(path=CAPTURE / "mobile.png", full_page=True)
    for _ in rows:
        check_width(page)
        page.keyboard.press("ArrowRight")


def verify_live(page, url):
    page.goto(url)
    page.screenshot(path=CAPTURE / "live.png", full_page=True)
    box = page.locator("#prompt")
    box.fill("Отправить @контакт")
    page.locator("#go").click()
    page.wait_for_selector("#note.error")
    assert "контакт" in page.locator("#note").inner_text()
    phrase = "В самый важный момент в драке у нас закончилась мана."
    box.fill(phrase)
    original = {}
    initial_count = page.locator("#training").inner_text()
    for sampling in (False, True):
        page.locator("#randomize").set_checked(sampling)
        with page.expect_response("**/generate", timeout=90000) as waiting:
            box.press("Control+Enter")
        response = waiting.value
        assert response.ok
        result = response.json()
        page.wait_for_function("document.getElementById('category').innerText.includes('GPU')")
        assert not page.locator("#go").is_disabled()
        check_width(page)
        for key in ("base", "lora"):
            reply = result[key]
            assert reply["raw"] and page.locator("#" + key).inner_text() == reply["masked"]
        page.locator("#reveal").check()
        for key in ("base", "lora"):
            assert page.locator("#" + key).inner_text() == result[key]["raw"]
        page.locator("#reveal").uncheck()
        print(
            "GPU",
            sampling,
            "seconds",
            result["seconds"],
            "masked",
            [result[k]["masked"] for k in ("base", "lora")],
        )
        if not sampling:
            original = {k: result[k] for k in ("base", "lora")}
            page.screenshot(path=CAPTURE / "custom.png", full_page=True)
    page.locator("#randomize").uncheck()
    options = available_tones()
    assert page.locator("#tone option").count() == len(options) + bool(options)
    if options:
        for key in [*options, ""]:
            page.locator("#tone").select_option(key)
            assert page.locator("#lora").inner_text() == "…"
            with page.expect_response("**/generate", timeout=90000) as waiting:
                page.locator("#go").click()
            response = waiting.value
            assert response.ok, response.text()
            result = response.json()
            assert result["tone"] == (key or None)
            page.wait_for_function("document.getElementById('category').innerText.includes('GPU')")
            check_width(page)
            assert page.locator("#lora").inner_text() == result["lora"]["masked"]
            if key:
                assert options[key] in page.locator("#tunedTag").text_content()
                assert "адаптер реакций" in page.locator("#training").inner_text()
                flags = evaluate_one(phrase, key, result["lora"]["raw"])
                print("Tone", key, flags, result["lora"]["masked"])
                assert flags["both"] and not flags["risk"]
                page.screenshot(path=CAPTURE / "tones.png", full_page=True)
            else:
                assert page.locator("#training").inner_text() == initial_count
                assert all(result[k] == original[k] for k in ("base", "lora"))
                print("Default adapter and base output repeated after switching.")
    page.set_viewport_size(MOBILE)
    page.locator("#next").click()
    check_width(page)
    page.screenshot(path=CAPTURE / "live-mobile.png", full_page=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--port", default=18765, type=int)
    args = parser.parse_args()
    CAPTURE.mkdir(exist_ok=True, parents=True)
    run = Path("configs/selected.txt").read_text().strip()
    rows = replay(run, False)
    local_file = Path("output/demo.html").resolve()
    stored = json.loads(local_file.read_text().split("const all = ", 1)[1].split(";\n", 1)[0])
    assert stored == rows and len(rows) == 60
    assert all(c[k]["raw"] is None for c in rows for k in ("base", "lora"))
    assert not any(
        case[key]["raw"] in local_file.read_text()
        for case in replay(run, True)
        for key in ("base", "lora")
        if case[key]["raw"] and case[key]["masked"] != case[key]["raw"]
    )
    with sync_playwright() as session:
        browser = session.chromium.launch(headless=True, channel="chrome")
        errors = []
        page = browser.new_page(viewport=DESKTOP, offline=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        verify_offline(page, local_file.as_uri(), rows)
        assert not errors, errors
        if args.live:
            base = f"http://127.0.0.1:{args.port}/"
            live = browser.new_page(viewport=DESKTOP)
            live.on("pageerror", lambda e: errors.append(str(e)))
            live.route(
                "**/*",
                lambda route: (
                    route.continue_()
                    if urlparse(route.request.url).netloc == f"127.0.0.1:{args.port}"
                    else route.abort()
                ),
            )
            verify_live(live, base)
            assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
