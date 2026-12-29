"""Small persistence helpers for Phase 11 evaluation artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def save_json_record(
    record: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Save a JSON-serializable mapping."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(record), indent=2, sort_keys=True))
    return path


def save_metrics_csv(
    rows: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save homogeneous metric records to CSV."""
    if not rows:
        raise ValueError("At least one metric row is required.")

    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(str(key))

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    return path
