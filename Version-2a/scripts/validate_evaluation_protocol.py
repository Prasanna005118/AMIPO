#!/usr/bin/env python3
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.protocol.validate import load_registry, validate_registry, render_markdown

def main():
    p = argparse.ArgumentParser(description="Run read-only AMIPO ACEP registry validation.")
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--registry", type=Path, default=ROOT / "config/evaluation_protocol.yaml")
    p.add_argument("--output", type=Path, default=ROOT / "results/evaluation/protocol_audit")
    args = p.parse_args()
    report = validate_registry(load_registry(args.registry), args.project_root)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "acep_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output / "acep_validation.md").write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"\nReports written to: {args.output}")

if __name__ == "__main__":
    main()
