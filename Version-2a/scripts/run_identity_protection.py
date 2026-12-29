#!/usr/bin/env python3
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "protectors" / "research" / "identity_compartmentalization"
sys.path.insert(0, str(ROOT))
runpy.run_path(str(PACKAGE / "run_experiments.py"), run_name="__main__")
