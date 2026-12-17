"""Render only the locally generated notebook for visual QA, with no external requests."""

from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

cache = Path("tmp/notebook")
with sync_playwright() as session:
    browser = session.chromium.launch(headless=True, channel="chrome")
    page = browser.new_page(viewport={"width": 1280, "height": 920}, offline=True)
    page.route("https://**/*", lambda route: route.abort())
    page.goto((cache / "analysis.html").resolve().as_uri())
    figures = page.locator("img[src^='data:image/png']")
    assert figures.count() == 5
    for i, figure in enumerate(figures.all()):
        figure.screenshot(path=cache / f"chart{i}.png")
    page.screenshot(path=cache / "page.png", full_page=True)
    assert not page.locator(".jp-OutputArea-error").count()
    browser.close()
im = Image.open(cache / "page.png")
print("notebook dimensions", im.size)
im.thumbnail((480, 3500))
im.save(cache / "overview.png")
