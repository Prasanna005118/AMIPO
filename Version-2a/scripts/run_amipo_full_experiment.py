#!/usr/bin/env python3
"""Run the complete AMIPO experiment in the required order.

1) Train the six baseline attacker families.
2) Evaluate Phase-4 attackers and calculate pre-protection ILI.
3) Reuse the completed FA-SP v2.1 + Lexpanded-PPDB output, run the other five research protectors, and run MATP-v3.
4) Evaluate protected data with matched/adaptive attackers and utility diagnostics.
5) Calculate final matched ILI and assemble the utility report.

The script deliberately does not rerun dataset preparation (Phases 1-3), does
not repeat the IC policy search, and does not overwrite old outputs silently.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_manifest(path: Path, manifest: dict):
    """Atomically replace a run manifest so interruption cannot truncate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def output_exists(path) -> bool:
    """Expected outputs may be files or directories."""
    return Path(path).exists()


def run_stage(manifest, manifest_path, name, fn, *, resume=False, expected_outputs=()):
    expected_outputs = tuple(Path(p) for p in expected_outputs)
    previous = next((r for r in reversed(manifest.get("stages", []))
                     if r.get("name") == name), None)

    if resume and previous and previous.get("status") == "completed":
        missing = [str(p) for p in expected_outputs if not output_exists(p)]
        if not missing:
            print(f"[RESUME-SKIP] {name}: previously completed; outputs validated.", flush=True)
            return previous
        remaining = [str(p) for p in expected_outputs if output_exists(p)]
        if remaining:
            raise FileExistsError(
                f"Cannot safely rerun {name}: some outputs remain while others are missing. "
                "Back up/reconcile this stage's outputs manually before resuming. Existing:\n  "
                + "\n  ".join(remaining)
            )
        print(f"[RESUME-RERUN] {name}: completed record has no remaining outputs; rerunning.", flush=True)

    if resume and previous and previous.get("status") == "failed" and expected_outputs:
        existing = [p for p in expected_outputs if output_exists(p)]
        finished = previous.get("finished_at_utc")
        try:
            failed_at = datetime.fromisoformat(finished).timestamp()
        except (TypeError, ValueError):
            failed_at = float("inf")
        if len(existing) == len(expected_outputs) and all(p.stat().st_mtime >= failed_at for p in expected_outputs):
            recovered = {"name": name, "started_at_utc": utc_now(),
                         "finished_at_utc": utc_now(), "status": "completed",
                         "recovered_from_external_completion": True,
                         "verified_outputs": [str(p) for p in expected_outputs]}
            manifest.setdefault("stages", []).append(recovered)
            write_manifest(manifest_path, manifest)
            print(f"[RESUME-SKIP] {name}: all outputs were produced after the recorded failure.", flush=True)
            return recovered
        if existing:
            raise FileExistsError(
                f"Cannot safely rerun failed stage {name}: partial or older outputs already exist. "
                "Back them up and verify them before resuming. Existing:\n  "
                + "\n  ".join(str(p) for p in existing)
            )

    if resume and (not previous or previous.get("status") not in {"completed", "failed"}):
        existing = [str(p) for p in expected_outputs if output_exists(p)]
        if existing:
            raise FileExistsError(
                f"Cannot safely start/resume {name}: declared outputs already exist. "
                "Back them up and verify them before resuming:\n  " + "\n  ".join(existing)
            )

    record = {"name": name, "started_at_utc": utc_now(), "status": "running",
              "resumed": bool(resume)}
    manifest.setdefault("stages", []).append(record)
    manifest["status"] = "running"
    write_manifest(manifest_path, manifest)
    started = time.monotonic()
    print(f"\n{'=' * 20} {name.upper()} {'=' * 20}", flush=True)
    try:
        details = fn() or {}
        record.update(details)
        missing = [str(p) for p in expected_outputs if not output_exists(p)]
        if missing:
            raise FileNotFoundError("Stage did not produce required outputs:\n  " + "\n  ".join(missing))
        record["status"] = "completed"
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = repr(exc)
        record["traceback"] = traceback.format_exc()
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = utc_now()
        write_manifest(manifest_path, manifest)
        raise
    finally:
        record["duration_seconds"] = round(time.monotonic() - started, 3)
        record["finished_at_utc"] = utc_now()
        write_manifest(manifest_path, manifest)
    print(f"[{record['status'].upper()}] {name} ({record['duration_seconds']}s)", flush=True)
    return record


def latest_incomplete_run():
    manifests = sorted((ROOT / "results/pipeline_runs").glob("full_experiment_*/run_manifest.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    for path in manifests:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("project_root") == str(ROOT) and data.get("status") != "completed":
            return path, data
    raise FileNotFoundError(
        "No incomplete AMIPO full-experiment manifest was found under "
        "results/pipeline_runs/full_experiment_*/run_manifest.json. "
        "Start a new run without --resume."
    )


def run_module(module: str, *args: str):
    command = [sys.executable, "-m", module, *map(str, args)]
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def require_files(paths):
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required outputs/files missing:\n  " + "\n  ".join(missing))


def read_policy_key(explicit_key: str | None, config: dict) -> str:
    saved_policy = ROOT / "results/protectors/research/cross_platform/identity_compartmentalization_policy.json"
    saved_key = None
    if saved_policy.is_file():
        saved_key = json.loads(saved_policy.read_text(encoding="utf-8")).get("policy_key")
    configured = config.get("cross_platform", {}).get("params", {}).get("policy_key")
    key = explicit_key or saved_key or configured
    if not key:
        raise RuntimeError(
            "No selected Unrestricted-IC policy key was found. Expected "
            "results/protectors/research/cross_platform/identity_compartmentalization_policy.json "
            "or a non-null cross_platform.params.policy_key in config/research_protectors.yaml. "
            "The pipeline will not invent/select a policy."
        )
    key = str(key)
    if len(key) != 18 or set(key) - {"0", "1"}:
        raise ValueError(f"Invalid IC policy key {key!r}; expected exactly 18 binary digits.")
    if explicit_key and saved_key and explicit_key != saved_key:
        print("WARNING: --ic-policy-key overrides the previously saved policy key.", flush=True)
    elif saved_key and configured and saved_key != configured and not explicit_key:
        raise ValueError(
            "The saved IC policy artifact and config/research_protectors.yaml disagree. "
            "Resolve the policy mismatch or pass --ic-policy-key explicitly."
        )
    return key


def backup_existing_outputs(run_dir: Path, fresh: bool):
    targets = [
        "results/attackers",
        "results/models",
        "results/evaluation/phase4",
        "results/evaluation/phase8",
        "results/evaluation/stylometric_linksocial",
        "results/evaluation/temporal_matp_v3_gru",
        "results/evaluation/pre_protection_ili",
        "results/evaluation/final_amipo_utility",
        "results/protectors/research/metadata",
        "results/protectors/research/metadata_fa_ldp",
        "results/protectors/research/temporal",
        "results/protectors/research/behavioral",
        "results/protectors/research/cross_platform",
        "results/protectors/research/multimodal",
        "results/protectors/research/run_manifest.json",
    ]
    existing = [ROOT / rel for rel in targets if (ROOT / rel).exists()]
    if existing and not fresh:
        raise RuntimeError(
            "Existing experiment outputs would be overwritten. Re-run with --fresh "
            "to move them into this run's backups/ directory first:\n  "
            + "\n  ".join(str(p.relative_to(ROOT)) for p in existing)
        )
    backup_root = run_dir / "backups"
    for src in existing:
        dst = backup_root / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        print(f"[BACKUP] {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}", flush=True)

    # The selected FA-SP artifact lives in its own directory and is deliberately
    # excluded from backups. The shared research-protector manifest is backed up
    # above because each --only invocation replaces that file.
    return {"backed_up": [str(p.relative_to(ROOT)) for p in existing],
            "backup_root": str(backup_root.relative_to(ROOT))}


def prepare_protector_config(run_dir: Path, policy_key: str):
    source = ROOT / "config/research_protectors.yaml"
    if not source.is_file():
        raise FileNotFoundError(source)
    cfg = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    # Text protection is already complete: reuse the frozen FA-SP v2.1
    # implementation with its Lexpanded-PPDB output. Do not invoke the v3 runner.
    names = ["text", "metadata", "temporal", "behavioral", "cross_platform", "multimodal"]
    cfg["enabled_protectors"] = {name: (name != "text") for name in names}
    cfg.setdefault("cross_platform", {}).setdefault("params", {})["policy_key"] = policy_key
    target = run_dir / "config/research_protectors_full_run.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return target


def baseline_attackers():
    # The current run_attackers job factory has one LINKSOCIAL stylometric
    # comparison that depends on a protected profile. Defer only that job until
    # after the existing FA-SP v2.1 + Lexpanded-PPDB artifact; run PAN20/Discord now, then every
    # other current run_attackers job (including the CELink and temporal-fingerprint
    # supplementary attacker experiments).
    from attackers.stylometric.attacker import StylometricAttacker
    from scripts.run_attackers import build_jobs

    completed = []
    print("\n--- Baseline attacker: stylometric PAN20 + Discord ---", flush=True)
    started = time.monotonic()
    StylometricAttacker().run()
    completed.append({"attacker": "stylometric PAN20 + Discord",
                      "duration_seconds": round(time.monotonic()-started, 3)})

    jobs = build_jobs(argparse.Namespace(quick=False))
    for name, fn in jobs:
        if name == "stylometric_linksocial":
            print("[DEFERRED] LINKSOCIAL stylometric comparison requires the existing FA-SP PPDB-protected profiles; it runs after baseline evaluation.", flush=True)
            continue
        print(f"\n--- Baseline attacker job: {name} ---", flush=True)
        started = time.monotonic()
        fn()
        completed.append({"attacker_job": name,
                          "duration_seconds": round(time.monotonic()-started, 3)})
    return {"baseline_attacker_jobs_completed": completed,
            "deferred_until_after_FASP_v3": ["stylometric_linksocial"]}


def metadata_sweep(seeds, epsilons):
    for seed in seeds:
        output = f"results/protectors/research/metadata_fa_ldp/repeats/seed_{seed}"
        run_module("scripts.run_metadata_fa_ldp",
                   "--input", "data/metadata/metadata_v2.csv",
                   "--output", output,
                   "--seed", str(seed),
                   "--epsilons", *[str(x) for x in epsilons])
    required = [
        ROOT / f"results/protectors/research/metadata_fa_ldp/repeats/seed_{seed}/fa_ldp_eps_{eps:g}/metadata_v2_protected.csv"
        for seed in seeds for eps in epsilons
    ]
    require_files(required)
    return {"seeds": list(seeds), "epsilons": list(epsilons), "outputs_validated": len(required)}


def assemble_utility_report():
    phase8_dir = ROOT / "results/evaluation/phase8"
    utility_csv = phase8_dir / "phase8_utility_summary.csv"
    phase8_json = phase8_dir / "phase8_report.json"
    matp_root = ROOT / "results/protectors/research/temporal/matp_v3"
    matp_eval = ROOT / "results/evaluation/temporal_matp_v3_gru"
    metadata_summary = phase8_dir / "metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv"
    fasp_manifest = ROOT / "results/protectors/research/fasp_v2_2_lexpanded_ppdb/run_manifest.json"
    require_files([utility_csv, phase8_json, metadata_summary, fasp_manifest,
                   matp_eval / "aggregate_metrics.csv", matp_eval / "multi_profile_comparison.json"])
    utility_rows = pd.read_csv(utility_csv).to_dict(orient="records")
    metadata_rows = pd.read_csv(metadata_summary).to_dict(orient="records")
    phase8_md = phase8_dir / "PHASE8_REPORT.md"
    if phase8_md.is_file():
        md_text = phase8_md.read_text(encoding="utf-8")
        md_text = md_text.replace(
            "- Existing protectors were not rerun.",
            "- Protectors were executed earlier in this full pipeline; this step only computes diagnostics."
        )
        phase8_md.write_text(md_text, encoding="utf-8")
    matp_reports = {}
    for profile in ("mild", "moderate", "strong"):
        p = matp_root / profile / "matp_report.json"
        require_files([p])
        matp_reports[profile] = json.loads(p.read_text(encoding="utf-8"))
    result = {
        "generated_at_utc": utc_now(),
        "status": "completed",
        "no_global_utility_score": True,
        "phase8_report": json.loads(phase8_json.read_text(encoding="utf-8")),
        "phase8_diagnostics_context": "Protectors were executed earlier in this orchestrated run; this report step only computed diagnostics.",
        "phase8_utility_summary": utility_rows,
        "metadata_fa_ldp_adaptive_summary": metadata_rows,
        "matp_v3_protector_utility": matp_reports,
        "matp_v3_paired_gru_privacy_metrics": pd.read_csv(matp_eval / "aggregate_metrics.csv").to_dict(orient="records"),
        "matp_v3_paired_gru_report": json.loads((matp_eval / "multi_profile_comparison.json").read_text(encoding="utf-8")),
        "fasp_v2_1_ppdb_manifest": json.loads(fasp_manifest.read_text(encoding="utf-8")),
        "interpretation": [
            "Utility measures remain protector-specific and heterogeneous; no single global utility percentage is computed.",
            "MATP-v3 duration/gap diagnostics describe perturbation distortion, while the paired GRU metrics describe attacker performance; they are not interchangeable.",
            "Behavioural feature change, multimodal embedding integrity, and metadata numeric distortion are diagnostics, not proof of downstream task utility.",
            "The Phase-8 utility report includes AR(1) temporal diagnostics; MATP-v3 utility is included separately from its own per-profile reports."
        ],
        "source_paths": {
            "phase8_utility_summary": "results/evaluation/phase8/phase8_utility_summary.csv",
            "phase8_report": "results/evaluation/phase8/phase8_report.json",
            "matp_v3_reports": "results/protectors/research/temporal/matp_v3/{mild,moderate,strong}/matp_report.json",
            "matp_v3_paired_gru": "results/evaluation/temporal_matp_v3_gru/aggregate_metrics.csv",
            "metadata_summary": "results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv",
            "fasp_v2_1_ppdb_manifest": "results/protectors/research/fasp_v2_2_lexpanded_ppdb/run_manifest.json",
            "stylometric_linksocial_evaluation": "results/evaluation/stylometric_linksocial",
            "legacy_ar1_paired_evaluation": "results/evaluation/phase8/temporal_paired_ar1"
        }
    }
    out = ROOT / "results/evaluation/final_amipo_utility"
    out.mkdir(parents=True, exist_ok=True)
    (out / "utility_report.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out / "UTILITY_INTERPRETATION.md").write_text(
        "# AMIPO utility report\\n\\n"
        "Utility is reported as separate protector-specific diagnostics. "
        "No single global utility score is calculated. See `utility_report.json` "
        "and `results/evaluation/phase8/phase8_utility_summary.csv`.\\n",
        encoding="utf-8"
    )
    return {"utility_report": str((out / "utility_report.json").relative_to(ROOT)),
            "utility_components": len(utility_rows), "matp_profiles": list(matp_reports)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fresh", action="store_true",
                    help="Start a new run, backing up existing generated outputs first.")
    ap.add_argument("--resume", action="store_true",
                    help="Resume the latest incomplete full-experiment run from its first incomplete stage.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ic-policy-key", default=None,
                    help="Optional explicit 18-bit Unrestricted-IC policy key. Otherwise use the saved policy artifact/config.")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--matp-seed", type=int, default=20261228)
    ap.add_argument("--matp-gru-seeds", type=int, nargs="+", default=[42,123,2026,7,99])
    ap.add_argument("--matp-epochs", type=int, default=12)
    ap.add_argument("--matp-batch-size", type=int, default=64)
    ap.add_argument("--metadata-seeds", type=int, nargs="+", default=[11,22,33,44,55])
    ap.add_argument("--metadata-epsilons", type=float, nargs="+", default=[0.5,1.0,2.0])
    ap.add_argument("--phase8-seed", type=int, default=42)
    ap.add_argument("--phase8-gru-epochs", type=int, default=8)
    ap.add_argument("--phase8-gru-batch-size", type=int, default=64)
    ap.add_argument("--catboost-iterations", type=int, default=500)
    a = ap.parse_args()
    if a.fresh and a.resume:
        ap.error("--fresh and --resume are mutually exclusive.")

    if not 0 <= a.alpha <= 1: raise ValueError("--alpha must be in [0,1].")
    if len(set(a.metadata_seeds)) != len(a.metadata_seeds): raise ValueError("Duplicate metadata seeds.")
    if len(set(a.matp_gru_seeds)) != len(a.matp_gru_seeds): raise ValueError("Duplicate MATP GRU seeds.")
    if not a.metadata_epsilons or any(x <= 0 for x in a.metadata_epsilons): raise ValueError("Metadata epsilons must be positive.")

    run_dir = None
    manifest_path = None
    manifest = {
        "project_root": str(ROOT), "run_id": "dry-run" if a.dry_run else None,
        "started_at_utc": utc_now(), "status": "preflight",
        "requested_order": [
            "baseline attackers", "baseline evaluation", "pre-protection ILI",
            "protectors", "protected attacker evaluation", "final ILI", "utility"
        ], "stages": [], "notes": [
            "Phases 1-3/data preparation are not rerun.",
            "The previously selected IC policy is applied; the policy search is not repeated.",
            "Five integrated research protectors are run (metadata, AR(1) temporal, behavioural, cross-platform IC, multimodal); the completed FA-SP v2.1 + Lexpanded-PPDB output is reused without rerunning text protection.",
            "The LINKSOCIAL stylometric comparison is deliberately deferred until after baseline evaluation and uses the existing FA-SP PPDB-protected profiles."
        ]
    }
    if a.resume:
        manifest_path, manifest = latest_incomplete_run()
        run_dir = manifest_path.parent
        print(f"RESUMING RUN: {manifest.get('run_id', run_dir.name)}", flush=True)
        print(f"Manifest: {manifest_path}", flush=True)
    elif not a.dry_run:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = ROOT / "results/pipeline_runs" / f"full_experiment_{run_id}"
        manifest_path = run_dir / "run_manifest.json"
        manifest["run_id"] = run_id

    try:
        config_path = ROOT / "config/research_protectors.yaml"
        if not config_path.is_file(): raise FileNotFoundError(config_path)
        base_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        required_project_files = [
            "experiments/runner.py",
            "experiments/configs/attacker_evaluation.json",
            "experiments/configs/ili_methodology.json",
            "scripts/run_research_protectors.py",
            "protectors/research/fasp_v2_1.py",
            "scripts/run_fasp_v2_1.py",
            "data/resources/lexpanded_ppdb/lexical_pairs.tsv",
            "scripts/run_metadata_fa_ldp.py",
            "scripts/run_temporal_matp_v3.py",
            "scripts/evaluate_temporal_matp_v3_gru.py",
            "scripts/evaluate_stylometric_linksocial.py",
            "scripts/run_phase8_attackers.py",
            "scripts/evaluate_metadata_fa_ldp.py",
            "scripts/evaluate_temporal_protection_paired.py",
            "scripts/run_phase8_evaluation.py",
            "scripts/calculate_pre_protection_ili.py",
            "scripts/calculate_full_ili_matp_v3.py",
            "data/stylometric/pan20.parquet",
            "data/stylometric/discord.parquet",
            "data/metadata/metadata_v2.csv",
            "data/sequences/xsitetraj_gru.parquet",
            "data/sequences/xsitetraj_hmm.parquet",
            "data/cross_platform/xsitetraj_pairs.parquet",
            "data/cross_platform/linksocial/profiles.parquet",
            "data/cross_platform/linksocial/pair_features.parquet",
            "data/multimodal/xsitetraj_features.parquet",
            "data/multimodal/modality_masks.parquet",
        ]
        missing_scripts = [rel for rel in required_project_files if not (ROOT / rel).is_file()]
        if missing_scripts:
            raise FileNotFoundError("Required current AMIPO scripts/configs/data missing:\n  " + "\n  ".join(missing_scripts))
        policy_key = read_policy_key(a.ic_policy_key, base_cfg)

        # Validate and reuse the already-completed FA-SP v2.1 implementation
        # configured with Lexpanded-PPDB. No FASP v3 review/approval workflow.
        fasp_dir = ROOT / "results/protectors/research/fasp_v2_2_lexpanded_ppdb"
        fasp_profiles = fasp_dir / "linksocial_profiles_protected.parquet"
        fasp_manifest_path = fasp_dir / "run_manifest.json"
        require_files([fasp_profiles, fasp_manifest_path])
        fasp_manifest = json.loads(fasp_manifest_path.read_text(encoding="utf-8"))
        fasp_version = str(fasp_manifest.get("version", ""))
        if fasp_version != "fasp_v2_2_lexpanded_ppdb":
            raise RuntimeError(
                f"Unexpected FA-SP manifest version {fasp_version!r}; expected "
                "'fasp_v2_2_lexpanded_ppdb'. Check the existing PPDB run manifest."
            )
        if int(fasp_manifest.get("changed_profiles", 0)) <= 0 or int(fasp_manifest.get("replacement_count", 0)) <= 0:
            raise RuntimeError(
                "The existing FA-SP PPDB manifest reports no changed profiles or replacements; "
                "refusing to treat it as an active text protector."
            )
        approved_count = int(fasp_manifest.get("replacement_count", 0))
    except Exception as exc:
        if not a.dry_run:
            manifest["status"] = "preflight_failed"
            manifest["error"] = repr(exc)
            manifest["traceback"] = traceback.format_exc()
            manifest["finished_at_utc"] = utc_now()
            if manifest_path is None:
                raise RuntimeError("Internal error: run manifest path was not initialized.") from exc
            write_manifest(manifest_path, manifest)
        raise
    manifest["fasp_protector"] = {
        "implementation": "protectors/research/fasp_v2_1.py",
        "backend": "Lexpanded-PPDB",
        "existing_output": "results/protectors/research/fasp_v2_2_lexpanded_ppdb/linksocial_profiles_protected.parquet",
        "manifest": "results/protectors/research/fasp_v2_2_lexpanded_ppdb/run_manifest.json",
        "replacement_count": approved_count,
        "reused_without_rerun": True,
    }
    manifest["ic_policy_key_used"] = policy_key

    if a.dry_run:
        print("DRY RUN: no files moved and no experiments executed.")
        print("Order:")
        for stage in [
            "baseline attacker suite training",
            "Phase-4 attacker evaluation with min dataset aggregation",
            "pre-protection ILI",
            "five research protectors (text FA-SP v2.1 + Lexpanded-PPDB is reused) + MATP-v3 (three profiles)",
            "five-seed metadata FA-LDP sweep",
            "LINKSOCIAL stylometric, Phase-8 adaptive, metadata, AR(1), and MATP-v3 evaluations",
            "Phase-8 utility diagnostics",
            "final six-family ILI across metadata epsilon x MATP-v3 profile"
        ]: print(" - " + stage)
        print("IC policy key:", policy_key)
        print("Existing FA-SP v2.1 + Lexpanded-PPDB replacements:", approved_count)
        print("DRY RUN COMPLETE: no run directory, manifest, backups, or experiment outputs were created.")
        return

    if a.resume:
        manifest["status"] = "running"
        manifest["resumed_at_utc"] = utc_now()
        manifest.setdefault("resume_events", []).append({"at_utc": utc_now(), "from": "--resume"})
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
    write_manifest(manifest_path, manifest)

    backup_record = next((r for r in reversed(manifest.get("stages", []))
                          if r.get("name") == "backup existing outputs"), None)
    interrupted_backup = bool(a.resume and backup_record and
                              backup_record.get("status") in {"running", "failed"})
    run_stage(manifest, manifest_path, "backup existing outputs",
              lambda: backup_existing_outputs(run_dir, a.fresh or interrupted_backup),
              resume=a.resume)
    temp_config_rel = manifest.get("temporary_protector_config") if a.resume else None
    temp_config = ROOT / temp_config_rel if temp_config_rel else prepare_protector_config(run_dir, policy_key)
    if not temp_config.is_file():
        temp_config = prepare_protector_config(run_dir, policy_key)
    manifest["temporary_protector_config"] = str(temp_config.relative_to(ROOT))
    write_manifest(manifest_path, manifest)

    run_stage(manifest, manifest_path, "baseline attacker suite", baseline_attackers,
              resume=a.resume, expected_outputs=[ROOT/"results/attackers", ROOT/"results/models"])
    def evaluate_baseline():
        run_module("experiments.runner", "--aggregation", "min",
                   "--manifest", "experiments/configs/attacker_evaluation.json",
                   "--bootstrap", "500")
        require_files([ROOT/"results/evaluation/phase4/attacker_evaluation.json"])
        return {"phase4_evaluation": "results/evaluation/phase4/attacker_evaluation.json"}
    run_stage(manifest, manifest_path, "Phase-4 baseline attacker evaluation", evaluate_baseline,
              resume=a.resume, expected_outputs=[ROOT/"results/evaluation/phase4/attacker_evaluation.json"])

    def calculate_pre_ili():
        run_module("scripts.calculate_pre_protection_ili", "--project-root", ".", "--alpha", str(a.alpha))
        require_files([ROOT/"results/evaluation/pre_protection_ili/pre_protection_ili.json"])
        return {"pre_protection_ili": "results/evaluation/pre_protection_ili/pre_protection_ili.json"}
    run_stage(manifest, manifest_path, "pre-protection ILI", calculate_pre_ili,
              resume=a.resume, expected_outputs=[ROOT/"results/evaluation/pre_protection_ili/pre_protection_ili.json",
                                                 ROOT/"results/evaluation/pre_protection_ili/pre_protection_family_scores.csv"])

    def run_all_protectors():
        # run_research_protectors.py does not consult enabled_protectors; it runs
        # every runner unless --only is supplied. Invoke each non-text protector
        # explicitly so the legacy text runner (FASP v3) is never executed.
        selected = ("metadata", "temporal", "behavioral", "cross_platform", "multimodal")
        protector_runs = {}
        protector_manifest_path = ROOT / "results/protectors/research/run_manifest.json"
        for protector_name in selected:
            run_module("scripts.run_research_protectors",
                       "--config", str(temp_config), "--only", protector_name)
            if not protector_manifest_path.is_file():
                raise FileNotFoundError(
                    f"Research protector runner did not write {protector_manifest_path}"
                )
            single_manifest = json.loads(protector_manifest_path.read_text(encoding="utf-8"))
            run_record = single_manifest.get("runs", {}).get(protector_name)
            if not run_record or run_record.get("status") != "success":
                raise RuntimeError(
                    f"Research protector {protector_name!r} did not report success: {run_record!r}"
                )
            protector_runs[protector_name] = run_record
        # Restore a combined manifest because each --only invocation writes its
        # own one-entry manifest to the same project path.
        combined_manifest = {
            "created_at_utc": utc_now(),
            "project_root": str(ROOT),
            "runs": protector_runs,
            "text_protector": {
                "status": "reused_existing",
                "implementation": "protectors/research/fasp_v2_1.py",
                "backend": "Lexpanded-PPDB",
                "output": "results/protectors/research/fasp_v2_2_lexpanded_ppdb/linksocial_profiles_protected.parquet",
            },
        }
        write_manifest(protector_manifest_path, combined_manifest)
        protector_outputs = [
        ROOT/"results/protectors/research/fasp_v2_2_lexpanded_ppdb/linksocial_profiles_protected.parquet",
        ROOT/"results/protectors/research/metadata/metadata_v2_protected.csv",
        ROOT/"results/protectors/research/temporal/xsitetraj_gru_temporal_protected.parquet",
        ROOT/"results/protectors/research/behavioral/xsitetraj_gru_behavioral_protected.parquet",
        ROOT/"results/protectors/research/cross_platform/linksocial_pair_features_ic_protected.parquet",
        ROOT/"results/protectors/research/multimodal/xsitetraj_multimodal_representations_protected.parquet",
        ]
        require_files(protector_outputs)
        fasp_manifest_path = ROOT / "results/protectors/research/fasp_v2_2_lexpanded_ppdb/run_manifest.json"
        fasp_manifest = json.loads(fasp_manifest_path.read_text(encoding="utf-8"))
        return {"protector_manifest": "results/protectors/research/run_manifest.json",
                "fasp_implementation": "fasp_v2_1.py",
                "fasp_backend": "Lexpanded-PPDB",
                "fasp_reused_existing_output": True,
                "fasp_replacement_count": int(fasp_manifest.get("replacement_count", 0)),
                "fasp_changed_profiles": int(fasp_manifest.get("changed_profiles", 0))}
    run_stage(manifest, manifest_path, "five research protectors (FA-SP PPDB output reused)", run_all_protectors,
              resume=a.resume, expected_outputs=[
                  ROOT/"results/protectors/research/fasp_v2_2_lexpanded_ppdb/linksocial_profiles_protected.parquet",
                  ROOT/"results/protectors/research/metadata/metadata_v2_protected.csv",
                  ROOT/"results/protectors/research/temporal/xsitetraj_gru_temporal_protected.parquet",
                  ROOT/"results/protectors/research/behavioral/xsitetraj_gru_behavioral_protected.parquet",
                  ROOT/"results/protectors/research/cross_platform/linksocial_pair_features_ic_protected.parquet",
                  ROOT/"results/protectors/research/multimodal/xsitetraj_multimodal_representations_protected.parquet",
                  ROOT/"results/protectors/research/run_manifest.json"])

    def run_matp():
        run_module("scripts.run_temporal_matp_v3", "--profile", "all", "--seed", str(a.matp_seed))
        require_files([ROOT/f"results/protectors/research/temporal/matp_v3/{p}/xsitetraj_matp_features.parquet"
                       for p in ("mild","moderate","strong")])
        return {"profiles": ["mild","moderate","strong"], "seed": a.matp_seed}
    run_stage(manifest, manifest_path, "MATP-v3 temporal protector profiles", run_matp,
              resume=a.resume, expected_outputs=[ROOT/f"results/protectors/research/temporal/matp_v3/{p}/xsitetraj_matp_features.parquet"
                                                 for p in ("mild", "moderate", "strong")])

    run_stage(manifest, manifest_path, "five-seed FA-LDP sweep",
              lambda: metadata_sweep(a.metadata_seeds, a.metadata_epsilons), resume=a.resume,
              expected_outputs=[ROOT/f"results/protectors/research/metadata_fa_ldp/repeats/seed_{seed}/fa_ldp_eps_{eps:g}/metadata_v2_protected.csv"
                                for seed in a.metadata_seeds for eps in a.metadata_epsilons])

    run_stage(manifest, manifest_path, "LINKSOCIAL stylometric protected evaluation",
              lambda: (run_module("scripts.evaluate_stylometric_linksocial",
                                  "--protected-profiles",
                                  "results/protectors/research/fasp_v2_2_lexpanded_ppdb/linksocial_profiles_protected.parquet",
                                  "--output-dir", "results/evaluation/stylometric_linksocial") or {}),
              resume=a.resume, expected_outputs=[ROOT/"results/evaluation/stylometric_linksocial"])
    run_stage(manifest, manifest_path, "Phase-8 adaptive protected attacker evaluation",
              lambda: (run_module("scripts.run_phase8_attackers",
                                  "--seed", str(a.phase8_seed),
                                  "--gru-epochs", str(a.phase8_gru_epochs),
                                  "--gru-batch-size", str(a.phase8_gru_batch_size),
                                  "--catboost-iterations", str(a.catboost_iterations)) or {}),
              resume=a.resume, expected_outputs=[ROOT/"results/evaluation/phase8/attackers/phase8_adaptive_attacker_suite.json"])
    run_stage(manifest, manifest_path, "metadata FA-LDP adaptive evaluation",
              lambda: (run_module("scripts.evaluate_metadata_fa_ldp",
                                  "--project-root", ".", "--bootstrap", "2000") or {}),
              resume=a.resume, expected_outputs=[
                  ROOT/"results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_per_seed.csv",
                  ROOT/"results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_paired_deltas.csv",
                  ROOT/"results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv",
                  ROOT/"results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_report.json"])
    run_stage(manifest, manifest_path, "legacy AR(1) paired temporal evaluation",
              lambda: (run_module("scripts.evaluate_temporal_protection_paired",
                                  "--original", "data/sequences/xsitetraj_gru.parquet",
                                  "--protected", "results/protectors/research/temporal/xsitetraj_gru_temporal_protected.parquet",
                                  "--output", "results/evaluation/phase8/temporal_paired_ar1") or {}),
              resume=a.resume, expected_outputs=[ROOT/"results/evaluation/phase8/temporal_paired_ar1"])
    run_stage(manifest, manifest_path, "MATP-v3 five-seed paired GRU evaluation",
              lambda: (run_module("scripts.evaluate_temporal_matp_v3_gru",
                                  "--epochs", str(a.matp_epochs),
                                  "--batch-size", str(a.matp_batch_size),
                                  "--seeds", *[str(x) for x in a.matp_gru_seeds]) or {}),
              resume=a.resume, expected_outputs=[
                  ROOT/"results/evaluation/temporal_matp_v3_gru/aggregate_metrics.csv",
                  ROOT/"results/evaluation/temporal_matp_v3_gru/multi_profile_comparison.json"])
    run_stage(manifest, manifest_path, "Phase-8 utility diagnostics",
              lambda: (run_module("scripts.run_phase8_evaluation",
                                  "--project-root", ".", "--output", "results/evaluation/phase8") or {}),
              resume=a.resume, expected_outputs=[ROOT/"results/evaluation/phase8/phase8_utility_summary.csv",
                                                 ROOT/"results/evaluation/phase8/phase8_report.json"])
    run_stage(manifest, manifest_path, "final matched ILI (MATP-v3)",
              lambda: (run_module("scripts.calculate_full_ili_matp_v3",
                                  "--project-root", ".", "--alpha", str(a.alpha)) or {}),
              resume=a.resume, expected_outputs=[ROOT/"results/evaluation/phase8/ili_full_matp_v3/ili_scenario_comparison.csv"])
    run_stage(manifest, manifest_path, "final utility report assembly", assemble_utility_report,
              resume=a.resume, expected_outputs=[ROOT/"results/evaluation/final_amipo_utility/utility_report.json",
                                                 ROOT/"results/evaluation/final_amipo_utility/UTILITY_INTERPRETATION.md"])

    require_files([
        ROOT/"results/evaluation/phase8/ili_full_matp_v3/ili_scenario_comparison.csv",
        ROOT/"results/evaluation/final_amipo_utility/utility_report.json",
        ROOT/"results/evaluation/phase8/phase8_utility_summary.csv",
    ])
    manifest["status"] = "completed"
    manifest["finished_at_utc"] = utc_now()
    manifest["final_outputs"] = [
        "results/evaluation/pre_protection_ili/pre_protection_ili.json",
        "results/evaluation/phase8/ili_full_matp_v3/ili_scenario_comparison.csv",
        "results/evaluation/phase8/phase8_utility_summary.csv",
        "results/evaluation/final_amipo_utility/utility_report.json",
        str(manifest_path.relative_to(ROOT)),
    ]
    write_manifest(manifest_path, manifest)
    print("\nAMIPO FULL EXPERIMENT PIPELINE COMPLETED")
    print("Pre-protection ILI: results/evaluation/pre_protection_ili/pre_protection_ili.json")
    print("Final ILI:          results/evaluation/phase8/ili_full_matp_v3/ili_scenario_comparison.csv")
    print("Utility:            results/evaluation/final_amipo_utility/utility_report.json")
    print("Run manifest:       ", manifest_path)


if __name__ == "__main__":
    main()
