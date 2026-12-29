
# scripts/evaluate_classification_baselines.py

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
SEARCH_ROOT = ROOT / "results/attackers"
OUT = ROOT / "results/evaluation/classification_baselines"


def evaluate(frame, path):
    if not {"y_true", "y_pred"}.issubset(frame.columns):
        return None

    data = frame[["y_true", "y_pred"]].dropna()
    if data.empty:
        return None

    y_true = data.y_true.to_numpy()
    y_pred = data.y_pred.to_numpy()

    classes, counts = np.unique(y_true, return_counts=True)
    majority_class = classes[np.argmax(counts)]
    prior_prediction = np.full(len(y_true), majority_class)

    attacker_macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    prior_macro_f1 = f1_score(
        y_true, prior_prediction, average="macro", zero_division=0
    )

    return {
        "artifact": str(path.relative_to(ROOT)),
        "rows": len(data),
        "class_distribution": {
            str(k): int(v) for k, v in zip(classes, counts)
        },
        "majority_class": str(majority_class),
        "attacker_macro_f1": float(attacker_macro_f1),
        "prior_only_macro_f1": float(prior_macro_f1),
        "baseline_adjusted_leakage": (
            float(max(0.0, (attacker_macro_f1 - prior_macro_f1)
                      / (1.0 - prior_macro_f1)))
            if prior_macro_f1 < 1.0 else None
        ),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []

    files = sorted(SEARCH_ROOT.rglob("*.parquet"))

    for path in files:
        try:
            frame = pd.read_parquet(path)
            result = evaluate(frame, path)
            if result is not None:
                results.append(result)
                print(
                    f"{path.name}: "
                    f"attacker={result['attacker_macro_f1']:.4f} "
                    f"prior={result['prior_only_macro_f1']:.4f}"
                )
        except Exception as exc:
            print(f"Skipped {path}: {exc}")

    output = pd.DataFrame(results)
    output.to_csv(OUT / "classification_baselines.csv", index=False)
    (OUT / "classification_baselines.json").write_text(
        json.dumps(results, indent=2)
    )

    print(f"\nEvaluated {len(results)} prediction artifacts.")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()

