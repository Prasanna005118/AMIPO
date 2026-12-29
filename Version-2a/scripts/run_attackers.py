from __future__ import annotations
import subprocess
import sys
import argparse
import csv
import hashlib
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from attackers.metadata.attacker import MetadataAttacker
from attackers.temporal.attacker import TemporalAttacker
from attackers.behavioural.attacker import BehaviouralAttacker
from attackers.behavioural.celink_attacker import CelinkBehaviouralAttacker
from attackers.behavioural.celink_temporal_experiments import (
    main as run_celink_temporal,
)
from attackers.cross_platform.attacker import CrossPlatformAttacker
from attackers.cross_platform.linksocial_attacker import (
    main as run_linksocial,
)
from attackers.multimodal.attacker import MultimodalAttacker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"
RUNS_ROOT = RESULTS_ROOT / "evaluation" / "attacker_runs"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def snapshot_results(excluded_root: Path) -> dict[str, tuple[int, int]]:
    """Capture file size and modification time without hashing every file."""
    snapshot = {}

    if not RESULTS_ROOT.exists():
        return snapshot

    for path in RESULTS_ROOT.rglob("*"):
        if not path.is_file():
            continue

        try:
            path.relative_to(excluded_root)
            continue
        except ValueError:
            pass

        try:
            stat = path.stat()
            relative = path.relative_to(RESULTS_ROOT).as_posix()
            snapshot[relative] = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            continue

    return snapshot


def collect_changed_artifacts(
    before: dict[str, tuple[int, int]],
    excluded_root: Path,
) -> list[dict[str, Any]]:
    after = snapshot_results(excluded_root)
    artifacts = []

    for relative, current in sorted(after.items()):
        if before.get(relative) == current:
            continue

        path = RESULTS_ROOT / relative

        try:
            artifacts.append({
                "path": relative,
                "size_bytes": current[0],
                "modified_time_ns": current[1],
                "sha256": sha256_file(path),
                "change": (
                    "created" if relative not in before else "modified"
                ),
            })
        except OSError as exc:
            artifacts.append({
                "path": relative,
                "size_bytes": current[0],
                "modified_time_ns": current[1],
                "sha256": None,
                "change": "created" if relative not in before else "modified",
                "hash_error": repr(exc),
            })

    return artifacts


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_artifact_csv(path: Path, jobs: list[dict[str, Any]]) -> None:
    rows = []

    for job in jobs:
        for artifact in job.get("artifacts", []):
            rows.append({
                "job": job["job"],
                "status": job["status"],
                "path": artifact["path"],
                "change": artifact["change"],
                "size_bytes": artifact["size_bytes"],
                "sha256": artifact.get("sha256"),
            })

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "job",
                "status",
                "path",
                "change",
                "size_bytes",
                "sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def classify_artifact(path: str) -> str:
    value = path.lower()

    if "stylometric" in value:
        return "stylometric"

    if "metadata" in value:
        return "metadata"

    if "temporal" in value or "gru" in value:
        return "temporal"

    if "celink" in value:
        return "behavioural_celink"

    if "behavioural" in value or "xsitetraj" in value:
        return "behavioural_or_xsitetraj"

    if "linksocial" in value or "cross_platform" in value:
        return "cross_platform"

    if "multimodal" in value:
        return "multimodal"

    return "unclassified"


def build_artifact_audit(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    inventory = []

    for job in jobs:
        for artifact in job.get("artifacts", []):
            path = artifact["path"]
            lower = path.lower()

            inventory.append({
                "job": job["job"],
                "path": path,
                "family": classify_artifact(path),
                "is_prediction_file": (
                    "prediction" in lower
                    or lower.endswith((".parquet", ".csv"))
                    and any(
                        token in lower
                        for token in ("ranking", "score", "probability")
                    )
                ),
                "split_hint": (
                    "validation" if "validation" in lower or "val_" in lower
                    else "test" if "test" in lower
                    else "train" if "train" in lower
                    else "unspecified"
                ),
                "is_metrics_file": (
                    "metric" in lower or "summary" in lower
                ),
            })

    by_family = {}
    for item in inventory:
        family = item["family"]
        by_family.setdefault(family, []).append(item)

    return {
        "description": (
            "Inventory of files created or modified during this run. "
            "Split hints are inferred from filenames only and must be "
            "verified against the producing code before ILI use."
        ),
        "artifact_count": len(inventory),
        "artifacts_by_family": by_family,
        "artifacts": inventory,
    }



def collect_dataset_lineage() -> dict[str, Any]:
    """Capture canonical source files and reject ambiguous/missing dataset lineage."""
    candidates = [
        "config.yaml", "data/dataset_manifest.json", "data/dataset_manifest.csv",
        "data/stylometric/pan20.parquet", "data/stylometric/pan20_schema.json",
        "data/stylometric/discord.parquet", "data/stylometric/discord_schema.json",
        "data/metadata/metadata_v2.csv",
        "data/sequences/xsitetraj_gru.parquet",
        "data/cross_platform/xsitetraj_pairs.parquet",
        "data/cross_platform/linksocial/profiles.parquet",
        "data/cross_platform/linksocial/identity_pairs.parquet",
        "data/cross_platform/linksocial/pair_features.parquet",
        "data/multimodal/xsitetraj_features.parquet",
        "data/multimodal/modality_masks.parquet",
        "data/sequences/xsitetraj_hmm.parquet",
        "results/protectors/research/stylometric/linksocial_profiles_protected.parquet",
        "foursquare_twitter/x_train", "foursquare_twitter/y_train",
        "foursquare_twitter/x_test", "foursquare_twitter/y_test",
        "foursquare_twitter/foursquare_checkins",
        "flickr_yelp/x_train", "flickr_yelp/y_train",
        "flickr_yelp/x_test", "flickr_yelp/y_test",
        "flickr_yelp/foursquare_checkins",
        "foursquare_twitter/twitter_uid_tweeets", "foursquare_twitter/twitter_uid_tweets",
        "flickr_yelp/twitter_uid_tweets", "flickr_yelp/twitter_uid_tweeets",
    ]
    lineage = {}
    missing = []
    for relative in candidates:
        path = PROJECT_ROOT / relative
        if path.is_file():
            lineage[relative] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        elif relative in {"config.yaml", "data/metadata/metadata_v2.csv",
                          "data/sequences/xsitetraj_gru.parquet",
                          "data/cross_platform/linksocial/profiles.parquet",
                          "data/cross_platform/linksocial/identity_pairs.parquet",
                          "data/cross_platform/linksocial/pair_features.parquet",
                          "data/cross_platform/xsitetraj_pairs.parquet",
                          "data/sequences/xsitetraj_hmm.parquet",
                          "data/multimodal/xsitetraj_features.parquet",
                          "data/multimodal/modality_masks.parquet",
                          "results/protectors/research/stylometric/linksocial_profiles_protected.parquet",
                          "foursquare_twitter/x_train", "foursquare_twitter/y_train",
                          "foursquare_twitter/x_test", "foursquare_twitter/y_test",
                          "foursquare_twitter/foursquare_checkins",
                          "flickr_yelp/x_train", "flickr_yelp/y_train",
                          "flickr_yelp/x_test", "flickr_yelp/y_test",
                          "flickr_yelp/foursquare_checkins"}:
            missing.append(relative)
    for folder in ("foursquare_twitter", "flickr_yelp"):
        alternatives = [Path(folder) / name for name in ("twitter_uid_tweeets", "twitter_uid_tweets")]
        if not any((PROJECT_ROOT / rel).is_file() for rel in alternatives):
            missing.append(f"{folder}/(twitter_uid_tweeets|twitter_uid_tweets)")
    if missing:
        raise FileNotFoundError(f"Canonical Phase 4 inputs missing: {missing}")
    return lineage

def build_jobs(args: argparse.Namespace) -> list[tuple[str, Callable[[], Any]]]:
    jobs = []

    # 1. Stylometric: LINKSOCIAL biography-only attacker.
    # Runs baseline, frozen-attacker, and adaptive-attacker protocols.
    protected_profiles = (
        PROJECT_ROOT
        / "results"
        / "protectors"
        / "research"
        / "stylometric"
        / "linksocial_profiles_protected.parquet"
    )
    jobs.append((
        "stylometric_linksocial",
        lambda: subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluate_stylometric_linksocial",
                "--root",
                str(PROJECT_ROOT),
                "--protected-profiles",
                str(protected_profiles),
            ],
            check=True,
        ),
    ))

    # 2. Metadata.
    jobs.append((
        "metadata",
        lambda: MetadataAttacker(
            iterations=80 if args.quick else 500
        ).run(),
    ))

    # 3. Temporal GRU.
    jobs.append((
        "temporal_gru",
        lambda: TemporalAttacker(
            epochs=2 if args.quick else 12
        ).run(),
    ))

    # 4. XSiteTraj behavioural HMM.
    jobs.append((
        "behavioural_xsitetraj_hmm",
        lambda: BehaviouralAttacker(
            iterations=8 if args.quick else 30,
            n_init=2 if args.quick else 5,
        ).run(),
    ))

    # 5. CELink behavioural HMM baseline.
    jobs.append((
        "behavioural_celink_hmm",
        lambda: CelinkBehaviouralAttacker(
            iterations=8 if args.quick else 30,
            n_init=1 if args.quick else 3,
        ).run(),
    ))

    # 6. CELink temporal fingerprint experiments.
    jobs.append((
        "behavioural_celink_temporal_fingerprints",
        run_celink_temporal,
    ))

    # 7. XSiteTraj Siamese cross-platform attacker.
    jobs.append((
        "cross_platform_xsitetraj_siamese",
        lambda: CrossPlatformAttacker(
            epochs=2 if args.quick else 20
        ).run(),
    ))

    # 8. LINKSOCIAL model comparison.
    jobs.append((
        "cross_platform_linksocial",
        run_linksocial,
    ))

    jobs.append(
        (
            "xsitetraj_temporal_fingerprints",
            lambda: subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.run_xsitetraj_temporal_fingerprints",
                ],
                check=True,
            ),
        )
    )
    # 9. Multimodal attacker.
    jobs.append((
        "multimodal_mlp",
        lambda: MultimodalAttacker(
            epochs=2 if args.quick else 20
        ).run(),
    ))

    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete AMIPO attacker suite and inventory outputs."
    )
    parser.add_argument("--quick", action="store_true",
                        help="Shorten model training. Do not use for final ILI results.")
    parser.add_argument("--force-rebuild-baselines", action="store_true",
                        help="Explicitly permit rewriting canonical Phase 4 attacker artifacts.")
    args = parser.parse_args()

    lineage = collect_dataset_lineage()
    canonical_dir = RESULTS_ROOT / "attackers"
    existing = [p for p in canonical_dir.rglob("*") if p.is_file()] if canonical_dir.exists() else []
    if existing and not args.force_rebuild_baselines:
        raise SystemExit(
            "Canonical attacker artifacts already exist. Refusing to overwrite Phase 4 baselines. "
            "Use --force-rebuild-baselines only for an intentional, documented rebuild."
        )
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    jobs = build_jobs(args)
    job_records = []

    code_paths = [
        "scripts/run_attackers.py", "data/dataset_registry.py", "data/unified_loader.py",
        "attackers/metadata/attacker.py", "attackers/temporal/attacker.py",
        "attackers/behavioural/attacker.py", "attackers/cross_platform/attacker.py",
        "attackers/cross_platform/linksocial_attacker.py", "attackers/multimodal/attacker.py",
    ]
    code_lineage = {
        rel: sha256_file(PROJECT_ROOT / rel)
        for rel in code_paths if (PROJECT_ROOT / rel).is_file()
    }
    run_metadata = {
        "run_id": run_id,
        "started_at": utc_now(),
        "project_root": str(PROJECT_ROOT),
        "quick_mode": args.quick,
        "full_run": not args.quick,
        "baseline_rebuild_authorized": args.force_rebuild_baselines,
        "dataset_lineage": lineage,
        "dataset_lineage_sha256": hashlib.sha256(
            json.dumps(lineage, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "code_lineage_sha256": hashlib.sha256(
            json.dumps(code_lineage, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "code_lineage": code_lineage,
        "expected_job_count": len(jobs),
        "jobs": [],
    }

    write_json(run_dir / "run_metadata.json", run_metadata)

    print("=" * 78)
    print("AMIPO COMPLETE ATTACKER RUN")
    print(f"Run ID: {run_id}")
    print(f"Full run: {run_metadata['full_run']}")
    print(f"Jobs: {len(jobs)}")
    print(f"Run records: {run_dir}")
    print("=" * 78)

    for index, (name, job) in enumerate(jobs, start=1):
        print(
            f"\n{'=' * 78}\n"
            f"[{index}/{len(jobs)}] RUNNING: {name.upper()}\n"
            f"{'=' * 78}",
            flush=True,
        )

        before = snapshot_results(run_dir)
        started_at = utc_now()
        start = time.perf_counter()

        record = {
            "job": name,
            "index": index,
            "started_at": started_at,
            "status": "running",
            "seconds": None,
            "error": None,
            "traceback": None,
            "artifacts": [],
        }

        try:
            job()

            record["status"] = "completed"

        except Exception as exc:
            record["status"] = "failed"
            record["error"] = repr(exc)
            record["traceback"] = traceback.format_exc()

            print(
                f"\nFAILED: {name}\n{record['traceback']}",
                flush=True,
            )

        finally:
            record["seconds"] = round(
                time.perf_counter() - start, 2
            )
            record["finished_at"] = utc_now()
            record["artifacts"] = collect_changed_artifacts(
                before,
                run_dir,
            )

            job_records.append(record)

            write_json(
                run_dir / "job_records.json",
                job_records,
            )

            write_artifact_csv(
                run_dir / "artifact_inventory.csv",
                job_records,
            )

            print(
                f"\n{record['status'].upper()}: {name} "
                f"({record['seconds']:.1f}s) | "
                f"artifacts changed: {len(record['artifacts'])}",
                flush=True,
            )

    completed = sum(
        item["status"] == "completed" for item in job_records
    )
    failed = sum(
        item["status"] == "failed" for item in job_records
    )

    final_metadata = {
        **run_metadata,
        "finished_at": utc_now(),
        "completed_jobs": completed,
        "failed_jobs": failed,
        "all_jobs_completed": (
            completed == len(jobs) and failed == 0
        ),
        "jobs": [
            {
                "job": item["job"],
                "status": item["status"],
                "seconds": item["seconds"],
                "artifact_count": len(item["artifacts"]),
                "error": item["error"],
            }
            for item in job_records
        ],
    }

    audit = build_artifact_audit(job_records)

    write_json(run_dir / "run_metadata.json", final_metadata)
    write_json(run_dir / "artifact_audit.json", audit)

    write_json(
        RESULTS_ROOT / "attackers" / "run_summary.json",
        {
            "run_id": run_id,
            "completed_jobs": completed,
            "failed_jobs": failed,
            "all_jobs_completed": final_metadata["all_jobs_completed"],
            "run_directory": str(run_dir.relative_to(PROJECT_ROOT)),
            "jobs": final_metadata["jobs"],
        },
    )

    print("\n" + "=" * 78)
    print("AMIPO ATTACKER RUN SUMMARY")
    print("=" * 78)

    for item in job_records:
        print(
            f"{item['job']:48s} "
            f"{item['status']:10s} "
            f"{item['seconds']:8.1f}s "
            f"artifacts={len(item['artifacts'])}"
        )

    print(f"\nCompleted: {completed}/{len(jobs)}")
    print(f"Failed: {failed}")
    print(f"Run directory: {run_dir}")
    print(f"Artifact inventory: {run_dir / 'artifact_inventory.csv'}")
    print(f"Artifact audit: {run_dir / 'artifact_audit.json'}")

    if failed:
        print(
            "\nWARNING: One or more jobs failed. "
            "The remaining jobs were still attempted."
        )
        raise SystemExit(1)

    if args.quick:
        print(
            "\nWARNING: This was not a complete final ILI run. "
            "Run again without --quick."
        )
    else:
        print("\nAll attacker jobs completed successfully.")


if __name__ == "__main__":
    main()
