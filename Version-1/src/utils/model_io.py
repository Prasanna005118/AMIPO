"""Persistence helpers for trained AMIPO attacker models.

The helpers save the complete fitted attacker object with joblib and keep a
JSON sidecar containing reproducibility metadata. They intentionally do not
serialize arbitrary Python objects from untrusted sources safely; only load
model artifacts that were produced by this project and stored in the AMIPO
Drive directory.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib


def _json_safe(value: Any) -> Any:
    """Convert common Python/scientific values into JSON-compatible values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    # numpy scalar support without requiring numpy explicitly here.
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


def _default_metadata() -> dict[str, Any]:
    """Return environment metadata useful for reproducibility."""
    metadata: dict[str, Any] = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }

    try:
        import sklearn

        metadata["scikit_learn_version"] = sklearn.__version__
    except Exception:
        metadata["scikit_learn_version"] = None

    try:
        import joblib as _joblib

        metadata["joblib_version"] = _joblib.__version__
    except Exception:
        metadata["joblib_version"] = None

    try:
        import pandas

        metadata["pandas_version"] = pandas.__version__
    except Exception:
        metadata["pandas_version"] = None

    try:
        import numpy

        metadata["numpy_version"] = numpy.__version__
    except Exception:
        metadata["numpy_version"] = None

    return metadata


def save_model(
    model: Any,
    model_path: str | Path,
    metadata: Mapping[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Save a complete fitted AMIPO attacker and a JSON metadata sidecar.

    Parameters
    ----------
    model:
        Complete fitted attacker instance, including its fitted feature
        extractor and label encoder.
    model_path:
        Destination ``.joblib`` path.
    metadata:
        Experiment/model metadata. Environment metadata is added automatically.
    overwrite:
        Whether an existing artifact may be replaced.

    Returns
    -------
    tuple[Path, Path]
        The model path and metadata JSON path.
    """
    model_path = Path(model_path)
    if model_path.suffix != ".joblib":
        raise ValueError("model_path must use the .joblib extension")
    if model_path.exists() and not overwrite:
        raise FileExistsError(
            f"Model already exists: {model_path}. Use overwrite=True to replace it."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = model_path.with_suffix(".json")

    if metadata_path.exists() and not overwrite:
        raise FileExistsError(
            f"Metadata already exists: {metadata_path}. Use overwrite=True to replace it."
        )

    joblib.dump(model, model_path, compress=3)

    record = _default_metadata()
    if metadata:
        record.update(_json_safe(dict(metadata)))
    record["model_artifact"] = model_path.name
    record["model_class"] = f"{model.__class__.__module__}.{model.__class__.__name__}"

    metadata_path.write_text(
        json.dumps(record, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    return model_path, metadata_path


def load_model(model_path: str | Path) -> Any:
    """Load a complete AMIPO attacker artifact from a trusted local path."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if model_path.suffix != ".joblib":
        raise ValueError("model_path must use the .joblib extension")
    return joblib.load(model_path)


def load_model_metadata(model_path: str | Path) -> dict[str, Any]:
    """Load the JSON sidecar associated with a model artifact."""
    model_path = Path(model_path)
    metadata_path = model_path.with_suffix(".json")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata artifact not found: {metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))
