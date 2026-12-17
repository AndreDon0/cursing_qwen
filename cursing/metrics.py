"""Record exactly the values exported to the local Prometheus collector, at full resolution."""

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

from prometheus_client import CollectorRegistry, Gauge, start_http_server


class Recorder:
    def __init__(self, path: Path, run: str, port=19868):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run = run
        self.registry = CollectorRegistry()
        self.gauges = {}
        self.started = time.monotonic()
        if port:
            self.server = start_http_server(port, addr="127.0.0.1", registry=self.registry)

    def log(self, **metrics):
        for name, value in metrics.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} diverged at {value}")
            if name not in self.gauges:
                self.gauges[name] = Gauge(
                    "dota_" + name, name, ["run"], registry=self.registry
                ).labels(self.run)
            self.gauges[name].set(value)
        record = dict(
            utc=datetime.now(UTC).isoformat(),
            elapsed=time.monotonic() - self.started,
            run=self.run,
            **metrics,
        )
        with self.path.open("a") as f:
            print(json.dumps(record, allow_nan=False), file=f)
        print(" ".join(f"{key}={value:.6g}" for key, value in metrics.items()), flush=True)
