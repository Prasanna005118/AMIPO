from __future__ import annotations
import json, os, platform, random, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed); random.seed(seed); np.random.seed(seed)
def collect_environment(seed: int) -> dict:
    versions = {}
    for name, module_name in [("pandas","pandas"),("numpy","numpy"),("pyyaml","yaml"),("scikit_learn","sklearn")]:
        try:
            module = __import__(module_name); versions[name] = getattr(module,"__version__","installed")
        except Exception: versions[name] = "unavailable"
    gpu, gpu_name = False, None
    try:
        import torch
        gpu = bool(torch.cuda.is_available())
        if gpu: gpu_name = torch.cuda.get_device_name(0)
    except Exception: pass
    return {"timestamp_utc":datetime.now(timezone.utc).isoformat(),"python_version":sys.version,"platform":platform.platform(),"machine":platform.machine(),"processor":platform.processor(),"seed":seed,**versions,"gpu_available":gpu,"gpu_name":gpu_name}
def save_environment(path: str | Path, seed: int) -> dict:
    metadata = collect_environment(seed); path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(metadata,indent=2),encoding="utf-8"); return metadata
