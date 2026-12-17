"""Generate provisioned Grafana JSON. No user messages or identifiers enter metrics."""

import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", help="Make a second dashboard locked to a completed experiment")
args = parser.parse_args()
run = args.run
selector = ""
period = {"from": "now-1h", "to": "now"}
if run:
    if not re.fullmatch(r"[a-z0-9_-]{1,28}", run):
        raise ValueError("Invalid run")
    entries = [json.loads(x) for x in Path(f"runs/{run}/metrics.jsonl").read_text().splitlines()]
    period = {
        "from": (datetime.fromisoformat(entries[0]["utc"]) - timedelta(seconds=4)).isoformat(),
        "to": (datetime.fromisoformat(entries[-1]["utc"]) + timedelta(seconds=4)).isoformat(),
    }
    selector = '{run="' + run + '"}'

DS = {"type": "prometheus", "uid": "dota-prom"}
panels = []
for i, (title, metrics, unit) in enumerate(
    [
        ("Потери на токен ответа", {"loss": "обучение", "val_loss": "проверка"}, "short"),
        ("Шаг оптимизатора", {"step": "шаг"}, "short"),
        ("Скорость обучения", {"learning_rate": "LR"}, "sci"),
        ("Норма градиента до ограничения", {"grad_norm": "норма"}, "short"),
        ("Токены в секунду без дополнения", {"tokens_per_second": "токены/с"}, "short"),
        ("Пиковая память PyTorch", {"peak_bytes": "занято"}, "bytes"),
        ("Примеры в обучении", {"examples": "обработано"}, "short"),
        ("Пройдено эпох", {"epoch": "эпоха"}, "short")
        if run
        else ("Обработка исходных реплик", {"prepared": "реплик"}, "short"),
    ]
):
    panel = {
        "id": i + 1,
        "title": title,
        "type": "timeseries",
        "datasource": DS,
        "gridPos": {"h": 8, "w": 12, "x": 12 * (i % 2), "y": 8 * (i // 2)},
        "targets": [
            {
                "refId": chr(65 + j),
                "datasource": DS,
                "expr": "dota_" + metric + selector,
                "legendFormat": "{{run}} · " + name,
                "range": True,
            }
            for j, (metric, name) in enumerate(metrics.items())
        ],
        "options": {
            "tooltip": {"mode": "multi"},
            "legend": {
                "showLegend": True,
                "displayMode": "list",
                "placement": "bottom",
                "calcs": ["lastNotNull"],
            },
        },
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "min": 0,
                "custom": {
                    "lineWidth": 2,
                    "fillOpacity": 8,
                    "showPoints": "never",
                    "spanNulls": False,
                },
            },
            "overrides": [],
        },
    }
    panels.append(panel)
dashboard = dict(
    uid=f"dota-{run}-ru" if run else "dota-ru",
    title=f"Чат горит. Обучение {run}" if run else "Русский игровой чат",
    schemaVersion=39,
    version=1,
    editable=False,
    timezone="browser",
    refresh="" if run else "10s",
    time=period,
    panels=panels,
)
Path(f"monitoring/dashboards/{run or 'training'}.json").write_text(
    json.dumps(dashboard, ensure_ascii=False, indent=2) + "\n"
)
