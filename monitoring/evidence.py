"""Confirm what Grafana actually scraped, and save the rendered local dashboard."""

import argparse
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from playwright.sync_api import sync_playwright

GRAFANA = "http://127.0.0.1:13021"


def read(path):
    r = requests.get(GRAFANA + path, timeout=10)
    r.raise_for_status()
    return r.json()


def export(run, out, channel):
    folder = Path("runs") / run
    history = [json.loads(row) for row in (folder / "metrics.jsonl").read_text().splitlines()]
    summary = json.loads((folder / "summary.json").read_text())
    uid = f"dota-{run}-ru"
    for i in range(20):
        try:
            dashboard = read("/api/dashboards/uid/" + uid)
            break
        except requests.HTTPError as error:
            if error.response.status_code != 404 or i == 19:
                raise
            time.sleep(1)
    panels = dashboard["dashboard"]["panels"]
    if len(panels) != 8:
        raise ValueError(f"Expected 8 panels, found {len(panels)}")
    a = math.floor(datetime.fromisoformat(history[0]["utc"]).timestamp()) - 4
    b = math.ceil(datetime.fromisoformat(history[-1]["utc"]).timestamp()) + 4
    url = GRAFANA + dashboard["meta"]["url"] + f"?from={a}000&to={b}000&kiosk&theme=dark"
    proxy = "/api/datasources/proxy/uid/dota-prom/api/v1/query"
    results = {}
    for panel in panels:
        for target in panel["targets"]:
            expr = target["expr"]
            key = expr.split("{")[0].removeprefix("dota_")
            response = requests.get(
                GRAFANA + proxy,
                params={"query": f"{expr}[{b - a}s]", "time": b},
                timeout=15,
            )
            response.raise_for_status()
            (series,) = response.json()["data"]["result"]
            values = series["values"]
            observed = [float(x) for _, x in values]
            written = [e[key] for e in history if key in e]
            # Gauges hold their value between scrapes. A few optimizer steps may
            # occur in one 2-second interval. JSONL always retains every update.
            if not set(observed).issubset(set(written)):
                raise ValueError(f"Grafana disagrees with {key} log")
            results[key] = dict(
                samples=len(values),
                distinct=len(set(observed)),
                last=observed[-1],
                first_utc_s=values[0][0],
                last_utc_s=values[-1][0],
            )
    if results["step"]["last"] != summary["steps"]:
        raise ValueError("Last step is missing in Prometheus")
    print(url, results["step"], flush=True)
    out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as session:
        browser = session.chromium.launch(headless=True, channel=channel)
        page = browser.new_page(
            viewport={"width": 1640, "height": 1320}, timezone_id="Europe/Moscow", locale="ru-RU"
        )
        page.route(
            "**/*",
            lambda route: (
                route.continue_()
                if urlparse(route.request.url).netloc == "127.0.0.1:13021"
                else route.abort()
            ),
        )
        page.goto(url, wait_until="domcontentloaded")
        page.get_by_text(panels[-1]["title"], exact=True).first.wait_for(timeout=45000)
        page.wait_for_function("document.querySelectorAll('canvas').length >= 8", timeout=25000)
        page.wait_for_timeout(1200)
        page.screenshot(path=out / "grafana.png")
        print(page.locator("body").inner_text()[:900])
        browser.close()
    evidence = dict(url=url, uid=uid, panels=len(panels), from_utc_s=a, to_utc_s=b, metrics=results)
    (out / "monitoring.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--channel", default="chrome")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_-]{1,28}", args.run):
        raise ValueError("Invalid run")
    export(args.run, args.out or Path("reports") / args.run, args.channel)
