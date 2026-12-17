"""Choose by held-out validation loss, without reading any of the three final evaluations."""

import argparse
import json
import re
from pathlib import Path

from cursing.ingest import REPORT, save_json


def read(path):
    return json.loads(path.read_text())


def select(names):
    results = {}
    common = None
    for name in names:
        if not re.fullmatch(r"[a-z0-9_-]+", name):
            raise ValueError("Invalid run name")
        config = read(Path("runs") / name / "config.json")
        if config["args"].get("tones"):
            raise ValueError("The reaction control uses its own task and validation data")
        check = read(REPORT / name / "training_check.json")
        valid = read(REPORT / name / "valid.json")
        if config["args"]["smoke"] or check["steps_checked"] != config["steps"]:
            raise ValueError("Choose only among finished full experiments")
        if valid["config"]["sha256_adapter"] != check["adapter_sha256"]:
            raise ValueError("Different adapter evaluated")
        key = {k: config[k] for k in ("source_hashes", "deepspeed", "system", "steps", "args")}
        key["args"] = {k: v for k, v in key["args"].items() if k not in ("run", "port", "balanced")}
        if common is not None and common != key:
            raise ValueError("Experiments are not comparable")
        common = key
        results[name] = dict(
            balanced=config["args"]["balanced"],
            checkpoint_step=check["best_step"],
            val_loss=check["val_loss"],
            reloaded_loss=valid["lora"]["nll"],
            sha256=check["adapter_sha256"],
        )
    return min(names, key=lambda x: results[x]["val_loss"]), results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--save", action="store_true", help="Use this choice for the demo")
    args = parser.parse_args()
    name, runs = select(args.names)
    result = dict(criterion="minimum validation answer NLL incl. EOS", selected=name, runs=runs)
    print(json.dumps(result, indent=2))
    if args.save:
        Path("configs/selected.txt").write_text(name + "\n")
        save_json(REPORT / "selection.json", result)
