"""Bind portable audit decisions to the exact sampled content, without exporting it."""

import hashlib
import json
from pathlib import Path

from cursing.ingest import save_json

DIGESTS = Path("data/audit_hashes.json")


def signature(items, columns):
    digest = hashlib.sha256()
    for row in items:
        digest.update(json.dumps([row[k] for k in columns], separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()


def bind(kind, items, columns, store=False):
    current = signature(items, columns)
    table = json.loads(DIGESTS.read_text()) if DIGESTS.exists() else {}
    if store:
        table[kind] = current
        save_json(DIGESTS, table)
    elif table.get(kind) != current:
        raise ValueError(
            f"{kind}: sample contents or order changed. Review them before reusing judgments."
        )
