from __future__ import annotations
import os, re
from pathlib import Path
from typing import Any
import yaml
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
def _expand(value: Any) -> Any:
    if isinstance(value, str): return _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict): return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list): return [_expand(v) for v in value]
    return value
def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    if not path.exists(): raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f: config = _expand(yaml.safe_load(f) or {})
    unresolved = []
    def scan(x):
        if isinstance(x, str) and "${" in x: unresolved.append(x)
        elif isinstance(x, dict):
            for v in x.values(): scan(v)
        elif isinstance(x, list):
            for v in x: scan(v)
    scan(config)
    if unresolved: raise EnvironmentError("Unresolved environment variables: " + ", ".join(unresolved))
    return config
def ensure_project_directories(config: dict[str, Any]) -> None:
    for key, value in config.get("paths", {}).items():
        if key.endswith("_dir") or key == "project_root": Path(value).mkdir(parents=True, exist_ok=True)
