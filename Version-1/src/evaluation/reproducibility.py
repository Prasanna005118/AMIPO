"""Reproducibility metadata collection for final AMIPO experiments."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def dataset_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of a dataset file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except Exception:
        return None
    return getattr(module, "__version__", None)


def _gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "available": False,
        "count": 0,
        "devices": [],
    }

    try:
        import torch

        info["available"] = bool(torch.cuda.is_available())
        info["count"] = int(torch.cuda.device_count())

        if info["available"]:
            info["devices"] = [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                }
                for index in range(info["count"])
            ]
            info["torch_cuda_version"] = torch.version.cuda
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"

    if not info["available"]:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            )
            names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if names:
                info["available"] = True
                info["count"] = len(names)
                info["devices"] = [{"index": i, "name": name} for i, name in enumerate(names)]
        except Exception:
            pass

    return info


def collect_environment_info(
    *,
    seed: int | None = None,
    dataset_path: str | Path | None = None,
    model_config: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect timestamp, dataset, software, hardware, and experiment metadata."""
    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "packages": {
            name: _package_version(name)
            for name in [
                "numpy",
                "pandas",
                "scipy",
                "sklearn",
                "matplotlib",
                "joblib",
                "yaml",
            ]
        },
        "hardware": {
            "cpu_count": os.cpu_count(),
            "gpu": _gpu_info(),
        },
    }

    if seed is not None:
        record["random_seed"] = int(seed)

    if dataset_path is not None:
        path = Path(dataset_path)
        record["dataset"] = {
            "path": str(path),
            "sha256": dataset_sha256(path),
            "size_bytes": path.stat().st_size,
        }

    if model_config is not None:
        record["model_config"] = dict(model_config)

    if extra is not None:
        record["extra"] = dict(extra)

    return record


def save_reproducibility_record(
    record: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Persist a reproducibility record as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(record), indent=2, sort_keys=True))
    return path
