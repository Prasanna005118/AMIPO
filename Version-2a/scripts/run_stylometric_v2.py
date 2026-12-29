
import json
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import pandas as pd
import yaml

from protectors.research.text_anonymizer import (
    TextAnonymizerConfig,
    StylometricTextAnonymizer,
)


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/cross_platform/linksocial/profiles.parquet"

OUTPUT_DIR = ROOT / "results/protectors/research/stylometric_v2"

CHECKPOINT = OUTPUT_DIR / "checkpoint.parquet"
REVIEW_CSV = OUTPUT_DIR / "review.csv"
FINAL_OUTPUT = OUTPUT_DIR / "linksocial_profiles_protected.parquet"
MANIFEST = OUTPUT_DIR / "run_manifest.json"

WORKERS = 2
MAX_IN_FLIGHT = WORKERS * 2
CHECKPOINT_INTERVAL = 20


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    with open(ROOT / "config.yaml", encoding="utf-8") as file:
        project_config = yaml.safe_load(file) or {}

    params = project_config.get("text_v2", {}).get("params", {})
    config = TextAnonymizerConfig(**params)

    original = pd.read_parquet(SOURCE)

    if "bio" not in original.columns:
        raise KeyError("LINKSOCIAL dataset has no bio column")

    total = len(original)

    # Initialize or resume.
    if CHECKPOINT.exists() and REVIEW_CSV.exists():
        protected = pd.read_parquet(CHECKPOINT)
        review = pd.read_csv(REVIEW_CSV)

        if len(protected) != total or len(review) != total:
            raise RuntimeError("Checkpoint size mismatch")

        if review["row_id"].tolist() != list(range(total)):
            raise RuntimeError("Checkpoint row ordering mismatch")

        print("Resuming previous run.")

    else:
        protected = original.copy(deep=True)

        review = pd.DataFrame({
            "row_id": range(total),
            "status": ["pending"] * total,
            "reason": [""] * total,
            "original_bio": original["bio"].fillna("").astype(str),
            "protected_bio": original["bio"].fillna("").astype(str),
        })

    pending = review.index[
        review["status"] == "pending"
    ].tolist()

    print(f"Profiles: {total}")
    print(f"Remaining: {len(pending)}")
    print(f"Workers: {WORKERS}")
    print(f"Maximum queued futures: {MAX_IN_FLIGHT}")

    protector = StylometricTextAnonymizer(config)

    def process_row(row_id):
        text = original.iloc[row_id]["bio"]

        result, status, reason = protector.transform_one(
            text,
            row_id=row_id,
        )

        return row_id, result, status, reason

    def save_checkpoint():
        protected.to_parquet(CHECKPOINT, index=False)
        review.to_csv(REVIEW_CSV, index=False)

    completed = 0
    pending_iter = iter(pending)
    active = {}

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:

        # Fill the initial bounded queue.
        for _ in range(min(MAX_IN_FLIGHT, len(pending))):
            row_id = next(pending_iter)
            future = executor.submit(process_row, row_id)
            active[future] = row_id

        while active:
            done, _ = wait(
                active,
                return_when=FIRST_COMPLETED,
            )

            for future in done:
                row_id = active.pop(future)

                try:
                    _, result, status, reason = future.result()
                except Exception as exc:
                    result = original.iloc[row_id]["bio"]
                    status = "error"
                    reason = f"worker_{type(exc).__name__}"

                protected.iat[
                    row_id,
                    protected.columns.get_loc("bio"),
                ] = result

                review.at[row_id, "protected_bio"] = (
                    result if isinstance(result, str) else ""
                )

                review.at[row_id, "status"] = status
                review.at[row_id, "reason"] = reason or ""

                completed += 1

                # Submit one replacement task.
                try:
                    next_id = next(pending_iter)
                    next_future = executor.submit(
                        process_row,
                        next_id,
                    )
                    active[next_future] = next_id

                except StopIteration:
                    pass

                if completed % CHECKPOINT_INTERVAL == 0:
                    save_checkpoint()

                    counts = review["status"].value_counts().to_dict()

                    print(
                        f"Completed {completed}/{len(pending)} | "
                        f"Rewritten: {counts.get('rewritten', 0)} | "
                        f"Unchanged: {counts.get('unchanged', 0)} | "
                        f"Rejected: {counts.get('rejected', 0)} | "
                        f"Errors: {counts.get('error', 0)}"
                    )

    save_checkpoint()

    # Integrity checks.
    if len(original) != len(protected):
        raise AssertionError("Row count changed")

    if not original.index.equals(protected.index):
        raise AssertionError("Index changed")

    non_bio_columns = [
        col for col in original.columns if col != "bio"
    ]

    for col in non_bio_columns:
        if not original[col].equals(protected[col]):
            raise AssertionError(f"Column changed: {col}")

    if (review["status"] == "pending").any():
        raise AssertionError("Some rows remain pending")

    protected.to_parquet(FINAL_OUTPUT, index=False)

    status_counts = review["status"].value_counts().to_dict()

    manifest = {
        "protector": "AMIPO Stylometric Protector v2",
        "input": str(SOURCE),
        "output": str(FINAL_OUTPUT),
        "review_csv": str(REVIEW_CSV),
        "rows": total,
        "workers": WORKERS,
        "max_in_flight": MAX_IN_FLIGHT,
        "checkpoint_interval": CHECKPOINT_INTERVAL,
        "model": config.model,
        "parameters": {
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "seed": config.seed,
            "rewrite_probability": config.rewrite_probability,
        },
        "status_counts": status_counts,
        "non_bio_columns_verified": True,
        "statistics": protector.get_statistics(),
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nRUN COMPLETE")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
