#!/usr/bin/env python3
"""Calculate the Phase-4 pre-protection ILI using AMIPO's selected methodology."""
from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

FAMILIES = {"stylometric", "metadata", "temporal", "behavioural", "cross_platform", "multimodal"}

def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required input not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--phase4-json", default="results/evaluation/phase4/attacker_evaluation.json")
    p.add_argument("--methodology-config", default="experiments/configs/ili_methodology.json")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--output-dir", default="results/evaluation/pre_protection_ili")
    a = p.parse_args()
    root = a.project_root.resolve()
    phase4 = read_json(root / a.phase4_json)
    method = read_json(root / a.methodology_config)
    if not 0 <= a.alpha <= 1:
        raise ValueError("--alpha must be in [0, 1].")
    if method.get("normalization") != "baseline" or method.get("dataset_aggregation") != "min":
        raise ValueError("Expected baseline normalization and min dataset aggregation.")
    if phase4.get("dataset_aggregation") != "min":
        raise ValueError("Run experiments.runner with --aggregation min before calculating pre-protection ILI.")
    missing = FAMILIES - set(phase4.get("family_scores", {}))
    if missing:
        raise ValueError(f"Missing Phase-4 family scores: {sorted(missing)}")
    scores = {k: float(phase4["family_scores"][k]) for k in FAMILIES}
    families = list(method["specialized_families"])
    weights = {k: float(v) for k, v in method["family_weights"].items()}
    if set(families) != set(weights) or not set(families).issubset(scores):
        raise ValueError("Invalid specialized family/weight configuration.")
    if any(v < 0 for v in weights.values()) or not abs(sum(weights.values()) - 1.0) < 1e-8:
        raise ValueError("Specialized weights must be nonnegative and sum to 1.")
    weighted = sum(scores[k] * weights[k] for k in families)
    maximum = max(scores.values())
    value = 100 * (a.alpha * maximum + (1 - a.alpha) * weighted)
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PRE_PROTECTION_PHASE4_BASELINE",
        "alpha": a.alpha, "dataset_aggregation": "min",
        "normalization": "baseline", "cumulative_aggregation": method.get("cumulative_aggregation"),
        "specialized_families": families, "specialized_weights": weights,
        "family_scores": scores, "maximum_component": maximum,
        "maximum_families": [k for k,v in scores.items() if abs(v-maximum)<1e-12],
        "specialized_weighted_mean": weighted, "pre_protection_ili": value,
        "phase4_evaluation": a.phase4_json, "methodology_config": a.methodology_config,
        "interpretation": "Pure Phase-4 pre-protection ILI. The final matched comparative ILI is calculated after protected-arm evaluation and may have a different matched baseline because some families use Phase-8 adaptive or MATP-v3 paired protocols."
    }
    out = root / a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "pre_protection_ili.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame([{"family":k,"baseline_normalized_leakage":v} for k,v in scores.items()]).to_csv(out/"pre_protection_family_scores.csv", index=False)
    print(f"Pre-protection ILI (alpha={a.alpha:g}): {value:.4f}")
    print(f"Report: {out/'pre_protection_ili.json'}")

if __name__ == "__main__":
    main()
