#!/usr/bin/env python3
"""Export AMIPO's approved research-result artifacts for a static Next.js portal.

The exporter creates a deterministic, versioned publication bundle from EXISTING
research outputs. It does not train attackers, rerun protectors, calculate new
experimental metrics, or modify source experiment artifacts.

Default output (relative to Version-2a):
    reports/webview/publish/
        amipo-research.json
        amipo-research.schema.json
        artifact-manifest.json
        README.md
        artifacts/<original-repository-relative-path>

The JSON is the website's normalized navigation/index contract. The copied
artifacts remain available in their original JSON/CSV/Markdown/YAML formats for
the technical audience. Only an explicit allowlist of report-oriented outputs is
published; raw datasets, profile rows, prediction rows, embeddings, checkpoints,
archives, credentials and caches are not copied.

Examples:
    python3 scripts/export_amipo_research_portal.py --project-root .
    python3 scripts/export_amipo_research_portal.py --project-root . --check
    python3 scripts/export_amipo_research_portal.py --project-root . --strict
    python3 scripts/export_amipo_research_portal.py --project-root . --list-sources

Python 3.10+. Standard-library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import mimetypes
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

EXPORTER_VERSION = "1.0.1"
SCHEMA_VERSION = "1.1.0"
DEFAULT_OUTPUT = "reports/webview/publish"
JSON_NAME = "amipo-research.json"
SCHEMA_NAME = "amipo-research.schema.json"
MANIFEST_NAME = "artifact-manifest.json"
README_NAME = "README.md"

# Explicit paths are preferred over broad recursive discovery. Paths are relative
# to Version-2a, not the parent AMIPO repository.
@dataclass(frozen=True)
class ArtifactSpec:
    key: str
    category: str
    candidates: tuple[str, ...] = ()
    globs: tuple[str, ...] = ()
    required: bool = False
    description: str = ""


SPECS: tuple[ArtifactSpec, ...] = (
    ArtifactSpec(
        "phase8_adaptive_suite", "adaptive_evaluation",
        candidates=(
            "results/evaluation/phase8/attackers/phase8_adaptive_attacker_suite.json",
            "results/evaluation/phase8_adaptive_attacker_suite.json",
        ), required=False,
        description="Core Phase 8 adaptive attacker suite (behavioural, multimodal and unrestricted IC).",
    ),
    ArtifactSpec(
        "phase8_report", "experiment_summary",
        candidates=("results/evaluation/phase8/phase8_report.json",),
        description="Consolidated Phase 8 privacy, utility and limitation report.",
    ),
    ArtifactSpec(
        "behavioural_adaptive_comparison", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/behavioural/comparison.json",),
        description="Behavioural original/protected adaptive comparison.",
    ),
    ArtifactSpec(
        "behavioural_original_test_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/behavioural/behavioural_original_test_metrics.json",),
        description="Raw behavioural original-attacker test metrics.",
    ),
    ArtifactSpec(
        "behavioural_original_validation_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/behavioural/behavioural_original_validation_metrics.json",),
        description="Raw behavioural original-attacker validation metrics.",
    ),
    ArtifactSpec(
        "behavioural_protected_validation_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/behavioural/behavioural_protected_validation_metrics.json",),
        description="Raw behavioural protected-adaptive-attacker validation metrics.",
    ),
    ArtifactSpec(
        "behavioural_protected_test_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/behavioural/behavioural_protected_test_metrics.json",),
        description="Raw behavioural protected-adaptive-attacker test metrics.",
    ),
    ArtifactSpec(
        "multimodal_adaptive_comparison", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/multimodal/comparison.json",),
        description="Multimodal original/protected adaptive comparison.",
    ),
    ArtifactSpec(
        "multimodal_original_test_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/multimodal/multimodal_original_test_metrics.json",),
        description="Raw multimodal original-attacker test metrics.",
    ),
    ArtifactSpec(
        "multimodal_original_validation_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/multimodal/multimodal_original_validation_metrics.json",),
        description="Raw multimodal original-attacker validation metrics.",
    ),
    ArtifactSpec(
        "multimodal_protected_validation_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/multimodal/multimodal_protected_validation_metrics.json",),
        description="Raw multimodal protected-adaptive-attacker validation metrics.",
    ),
    ArtifactSpec(
        "multimodal_protected_test_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/multimodal/multimodal_protected_test_metrics.json",),
        description="Raw multimodal protected-adaptive-attacker test metrics.",
    ),
    ArtifactSpec(
        "unrestricted_ic_adaptive_comparison", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/unrestricted_ic/comparison.json",),
        description="Unrestricted IC original/protected adaptive comparison.",
    ),
    ArtifactSpec(
        "unrestricted_ic_original_test_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/unrestricted_ic/linksocial_ic_original_test_metrics.json",),
        description="Raw LINKSOCIAL unrestricted-IC original test metrics.",
    ),
    ArtifactSpec(
        "unrestricted_ic_original_validation_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/unrestricted_ic/linksocial_ic_original_validation_metrics.json",),
        description="Raw LINKSOCIAL unrestricted-IC original validation metrics.",
    ),
    ArtifactSpec(
        "unrestricted_ic_protected_validation_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/unrestricted_ic/linksocial_ic_protected_validation_metrics.json",),
        description="Raw LINKSOCIAL unrestricted-IC protected validation metrics.",
    ),
    ArtifactSpec(
        "unrestricted_ic_protected_test_metrics", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/attackers/unrestricted_ic/linksocial_ic_protected_test_metrics.json",),
        description="Raw LINKSOCIAL unrestricted-IC protected adaptive test metrics.",
    ),
    ArtifactSpec(
        "three_family_adaptive_evidence", "adaptive_evaluation",
        candidates=("results/evaluation/phase8/three_family_adaptive_evidence.json",),
        required=True,
        description="Integrated evidence for stylometric, metadata and temporal adaptive evaluations.",
    ),
    ArtifactSpec(
        "three_family_adaptive_report", "research_report",
        candidates=("reports/THREE_FAMILY_ADAPTIVE_EVIDENCE.md",),
        description="Human-readable interpretation of the three-family adaptive integration.",
    ),
    ArtifactSpec(
        "metadata_adaptive_report", "adaptive_evaluation",
        candidates=(
            "results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_report.json",
            "results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.json",
        ),
        description="Detailed FA-LDP adaptive-evaluation summary.",
    ),
    ArtifactSpec(
        "metadata_adaptive_summary", "adaptive_evaluation",
        candidates=(
            "results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv",
            "results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_results.csv",
        ),
        description="Five-seed metadata leakage summary by epsilon.",
    ),
    ArtifactSpec(
        "temporal_matp_v3_comparison", "adaptive_evaluation",
        candidates=(
            "results/evaluation/temporal_matp_v3_gru/multi_profile_comparison.json",
            "results/evaluation/phase8/temporal_matp_v3_gru/multi_profile_comparison.json",
        ),
        description="MATP-v3 mild, moderate and strong adaptive Siamese-GRU comparisons.",
    ),
    ArtifactSpec(
        "ili_scenario_comparison", "integrated_leakage_index",
        candidates=(
            "results/evaluation/phase8/ili_full_matp_v3/ili_scenario_comparison.csv",
            "results/evaluation/ili_full_matp_v3/ili_scenario_comparison.csv",
        ), required=True,
        description="Nine custom-weight, minimum-aggregation ILI scenarios.",
    ),
    ArtifactSpec(
        "ili_alpha_sensitivity", "integrated_leakage_index",
        candidates=(
            "results/evaluation/phase8/ili_full_matp_v3/ili_alpha_sensitivity_all.csv",
            "results/evaluation/ili_full_matp_v3/ili_alpha_sensitivity_all.csv",
        ),
        description="Alpha sensitivity for the current ILI scenarios.",
    ),
    ArtifactSpec(
        "pre_protection_ili", "integrated_leakage_index",
        candidates=("results/evaluation/pre_protection_ili/pre_protection_ili.json",),
        description="Selected-methodology pre-protection ILI output.",
    ),
    ArtifactSpec(
        "pre_protection_family_scores", "integrated_leakage_index",
        candidates=("results/evaluation/pre_protection_ili/pre_protection_family_scores.csv",),
        description="Pre-protection family-level normalized leakage scores.",
    ),
    ArtifactSpec(
        "final_utility_interpretation", "research_report",
        candidates=("results/evaluation/final_amipo_utility/UTILITY_INTERPRETATION.md",),
        description="Human-readable interpretation of the final downstream utility evaluation.",
    ),
    ArtifactSpec(
        "final_utility_report", "downstream_utility",
        candidates=(
            "results/evaluation/final_amipo_utility/utility_report.json",
            "results/evaluation/phase8/downstream_utility/downstream_utility_report.json",
            "results/evaluation/phase8/downstream_utility_report.json",
            "results/evaluation/downstream_utility_report.json",
        ),
        description="Consolidated XSiteTraj downstream utility report.",
    ),
    ArtifactSpec(
        "phase8_utility_summary", "downstream_utility",
        candidates=("results/evaluation/phase8/phase8_utility_summary.csv",),
        description="Phase 8 utility diagnostics in their native metric units.",
    ),
    ArtifactSpec(
        "phase8_privacy_evidence", "protector_evaluation",
        candidates=("results/evaluation/phase8/final/phase8_privacy_evidence.csv",),
        description="Consolidated Phase 8 protector privacy evidence with protocol notes.",
    ),
    ArtifactSpec(
        "temporal_ar1_paired_report", "protector_evaluation",
        candidates=(
            "results/evaluation/phase8/temporal_paired_ar1/temporal_paired_report.json",
            "results/evaluation/temporal_paired_ar1/temporal_paired_report.json",
        ),
        description="Legacy AR(1) paired timestamp-fingerprint evaluation report.",
    ),
    ArtifactSpec(
        "stylometric_linksocial_report", "protector_evaluation",
        candidates=(
            "results/evaluation/stylometric_linksocial/stylometric_linksocial_report.json",
            "results/evaluation/phase8/stylometric/stylometric_report.json",
        ),
        description="LINKSOCIAL biography-only stylometric protection evaluation.",
    ),
    ArtifactSpec(
        "statistical_validation_report", "statistical_validation",
        candidates=(
            "results/evaluation/phase8/statistical_validation/statistical_validation_report.json",
            "results/evaluation/phase8/statistical_validation_report.json",
            "results/evaluation/statistical_validation_report.json",
        ),
        description="Paired effects, confidence intervals, sign-flip and Holm results.",
    ),
    ArtifactSpec(
        "phase4_attacker_evaluation", "baseline_evaluation",
        candidates=("results/evaluation/phase4/attacker_evaluation.json",),
        description="Phase 4 baseline attacker evaluation report.",
    ),
    ArtifactSpec(
        "published_baseline_summary", "published_baselines",
        candidates=(
            "reports/AMIPO_Gap2_Reports/results_summary.json",
            "reports/published_baselines/results_summary.json",
            "results/evaluation/published_baselines/results_summary.json",
        ),
        description="Machine-readable summary of the six Gap 2 adaptations.",
    ),
    ArtifactSpec(
        "gap2_master_report", "research_report",
        candidates=(
            "reports/AMIPO_Gap2_Reports/GAP2_MASTER_REPORT.md",
            "reports/published_baselines/GAP2_MASTER_REPORT.md",
        ),
        description="Consolidated Gap 2 methods, results, evidence tiers and limitations.",
    ),
    ArtifactSpec(
        "gap2_readme", "research_report",
        candidates=(
            "reports/AMIPO_Gap2_Reports/README.md",
            "reports/published_baselines/README.md",
        ),
        description="Gap 2 artifact index and evidence conventions.",
    ),
    ArtifactSpec(
        "pipeline_run_manifest", "experiment_run",
        candidates=(
            "results/pipeline_runs/full_experiment_20261229_165458/run_manifest.json",
            "results/pipeline_runs/20261229_165458/run_manifest.json",
        ),
        description="Manifest for the completed 15-stage integrated experiment run.",
    ),
    ArtifactSpec(
        "ili_methodology_config", "methodology_configuration",
        candidates=(
            "experiments/configs/ili_methodology.json",
            "config/ili_methodology.json",
            "configs/ili_methodology.json",
        ),
        description="Canonical user-selected ILI methodology configuration, if committed.",
    ),
)

# Constrained globs: these capture raw summary/report artifacts, not arbitrary
# result directories. The suffix and path checks below remain mandatory.
DISCOVERY_GLOBS: tuple[tuple[str, str, str], ...] = (
    ("published_baseline_report", "published_baselines", "results/evaluation/published_baselines/*/report.json"),
    ("published_baseline_individual_report", "research_report", "reports/AMIPO_Gap2_Reports/0*.md"),
    ("ili_scenario_report", "integrated_leakage_index", "results/evaluation/phase8/ili_full_matp_v3/epsilon_*/*/ili_report.json"),
    ("ili_family_scores", "integrated_leakage_index", "results/evaluation/phase8/ili_full_matp_v3/epsilon_*/*/ili_family_scores.csv"),
    ("ili_alpha_sensitivity_scenario", "integrated_leakage_index", "results/evaluation/phase8/ili_full_matp_v3/epsilon_*/*/ili_alpha_sensitivity.csv"),
)

ALLOWED_SUFFIXES = {".json", ".csv", ".md", ".txt", ".yaml", ".yml"}
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_BUNDLE_BYTES = 150 * 1024 * 1024
DENIED_PATH_PARTS = {
    "data", "datasets", "raw", "profiles", "predictions", "embeddings",
    "checkpoints", "models", "backups", "compressed", "cache", "__pycache__",
    ".venv", "venv", "site-packages", "node_modules",
}
DENIED_SUFFIXES = {
    ".parquet", ".feather", ".arrow", ".pkl", ".pickle", ".joblib", ".pt",
    ".pth", ".ckpt", ".tar", ".gz", ".zip", ".7z", ".sqlite", ".db",
}
SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
)
LOCAL_PATH_PATTERNS = (
    (re.compile(r"(?<![A-Za-z0-9])/(?:home|Users)/[^/\s\"'<>]+"), "/LOCAL_USER"),
    (re.compile(r"(?<![A-Za-z0-9])/mnt/data(?=/|\s|$)"), "/LOCAL_DATA"),
    (re.compile(r"(?i)(?<![A-Za-z0-9])[A-Z]:\\Users\\[^\\\s\"'<>]+"), "C:\\LOCAL_USER"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return [dict(row) for row in reader]


def parse_artifact(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return read_json(path)
    if suffix == ".csv":
        return read_csv_rows(path)
    if suffix in {".md", ".txt", ".yaml", ".yml"}:
        return path.read_text(encoding="utf-8", errors="strict")
    raise ValueError(f"Unsupported publication artifact type: {path}")


def repo_relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def sanitize_text(text: str) -> tuple[str, list[str]]:
    """Mask machine-local home/data roots while preserving research values and paths below them."""
    redactions: list[str] = []
    result = text
    for pattern, replacement in LOCAL_PATH_PATTERNS:
        result, count = pattern.subn(lambda _match, replacement=replacement: replacement, result)
        if count:
            redactions.append(f"{count} machine-local path prefix(es) replaced with {replacement}")
    return result, redactions


def sanitize_value(
    value: Any,
    *,
    trail: str = "$",
    non_finite_paths: list[str] | None = None,
) -> Any:
    """Make parsed source data strict-JSON-safe without inventing measurements.

    IEEE NaN/+Inf/-Inf values in source reports are represented as JSON null in
    the normalized website index and recorded in source_data_normalizations.
    The allowlisted raw artifact copy remains source-native (apart from the
    separately disclosed machine-path redaction policy).
    """
    if isinstance(value, float) and not math.isfinite(value):
        if non_finite_paths is not None:
            non_finite_paths.append(trail)
        return None
    if isinstance(value, str):
        return sanitize_text(value)[0]
    if isinstance(value, list):
        return [
            sanitize_value(item, trail=f"{trail}[{index}]", non_finite_paths=non_finite_paths)
            for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, child in value.items():
            safe_key = sanitize_text(str(key))[0]
            cleaned[safe_key] = sanitize_value(
                child,
                trail=f"{trail}.{safe_key}",
                non_finite_paths=non_finite_paths,
            )
        return cleaned
    return value


def public_artifact_bytes(path: Path) -> tuple[bytes, list[str]]:
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    safe_text, redactions = sanitize_text(text)
    return safe_text.encode("utf-8"), redactions


def is_safe_artifact(path: Path, root: Path) -> tuple[bool, str]:
    try:
        rel = PurePosixPath(repo_relative(path, root))
    except (ValueError, OSError):
        return False, "path is outside project root or cannot be resolved"
    if path.is_symlink():
        return False, "symbolic links are not published"
    if path.suffix.lower() in DENIED_SUFFIXES or path.suffix.lower() not in ALLOWED_SUFFIXES:
        return False, f"file extension {path.suffix!r} is not approved"
    parts_lower = {part.lower() for part in rel.parts}
    blocked = parts_lower & DENIED_PATH_PARTS
    # `data` can appear in a filename, but no directory named data is publishable.
    if blocked:
        return False, f"blocked directory component(s): {', '.join(sorted(blocked))}"
    try:
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            return False, f"file exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MiB per-file publication limit"
        raw = path.read_bytes()
    except OSError as exc:
        return False, f"cannot read file: {exc}"
    for pattern in SECRET_PATTERNS:
        if pattern.search(raw):
            return False, "possible credential/private-key material detected"
    return True, "approved summary/report artifact"


def git_metadata(root: Path, output_rel: str) -> dict[str, Any]:
    def run(args: list[str]) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args], check=True,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                timeout=5,
            )
            return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = run(["rev-parse", "HEAD"])
    branch = run(["branch", "--show-current"])
    git_root_text = run(["rev-parse", "--show-toplevel"])
    status = run(["status", "--porcelain", "--untracked-files=normal"])
    dirty_paths: list[str] = []
    output_rel_git = output_rel
    if git_root_text:
        try:
            output_rel_git = Path(root / output_rel).resolve().relative_to(Path(git_root_text).resolve()).as_posix()
        except ValueError:
            pass
    if status:
        for line in status.splitlines():
            if len(line) < 4:
                continue
            item = line[3:].strip()
            if " -> " in item:
                item = item.split(" -> ", 1)[1]
            item = item.strip('"')
            # Git reports paths relative to the repository root, which can be
            # the parent AMIPO repository rather than the Version-2a directory.
            if item == output_rel_git or item.startswith(output_rel_git.rstrip("/") + "/"):
                continue
            dirty_paths.append(item)
    return {
        "repository_detected": commit is not None,
        "source_commit": commit,
        "branch": branch,
        "working_tree_clean_excluding_export": bool(status is not None and not dirty_paths),
        "uncommitted_source_paths": sorted(dirty_paths),
        "provenance_note": (
            "Commit identifies the checked-out source revision. Generated bundle files are excluded from dirty-state evaluation."
            if commit else "Git metadata unavailable; source commit and branch are not asserted."
        ),
    }


def discover(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
    found: dict[str, dict[str, Any]] = {}
    missing: list[dict[str, str]] = []
    warnings: list[str] = []

    for spec in SPECS:
        candidates = [root / rel for rel in spec.candidates]
        existing = [p for p in candidates if p.is_file()]
        if len(existing) > 1:
            hashes = {sha256_file(p) for p in existing}
            if len(hashes) > 1:
                warnings.append(
                    f"Conflicting candidates for {spec.key}: "
                    + ", ".join(repo_relative(p, root) for p in existing)
                )
            # Prefer the first explicitly ordered canonical candidate, but the
            # conflict is visible and strict mode will fail on it.
        if existing:
            path = existing[0]
            safe, reason = is_safe_artifact(path, root)
            if safe:
                found[repo_relative(path, root)] = {
                    "id": spec.key, "category": spec.category,
                    "description": spec.description, "path": path,
                }
            else:
                warnings.append(f"Skipped {repo_relative(path, root)}: {reason}")
                if spec.required:
                    missing.append({"id": spec.key, "reason": f"required source artifact was rejected: {reason}", "candidates": "; ".join(spec.candidates)})
        elif spec.required:
            missing.append({"id": spec.key, "reason": "required source artifact not found", "candidates": "; ".join(spec.candidates)})
        else:
            missing.append({"id": spec.key, "reason": "optional source artifact not found", "candidates": "; ".join(spec.candidates)})

    for id_prefix, category, pattern in DISCOVERY_GLOBS:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            rel = repo_relative(path, root)
            if rel in found:
                continue
            safe, reason = is_safe_artifact(path, root)
            if not safe:
                warnings.append(f"Skipped {rel}: {reason}")
                continue
            stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", rel).strip("_").lower()
            found[rel] = {
                "id": f"{id_prefix}_{stem}", "category": category,
                "description": f"Raw report artifact discovered by approved pattern: {pattern}",
                "path": path,
            }

    artifacts = sorted(found.values(), key=lambda item: (item["category"], repo_relative(item["path"], root)))
    seen_ids: set[str] = set()
    for item in artifacts:
        if item["id"] in seen_ids:
            warnings.append(f"Duplicate artifact id generated: {item['id']}")
        seen_ids.add(item["id"])
    return artifacts, missing, warnings


def load_structured_sources(
    artifacts: list[dict[str, Any]], root: Path
) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    by_rel = {repo_relative(item["path"], root): item for item in artifacts}
    content: dict[str, Any] = {}
    parse_errors: list[str] = []
    normalizations: list[dict[str, Any]] = []
    for rel, item in by_rel.items():
        try:
            non_finite_paths: list[str] = []
            parsed_value = parse_artifact(item["path"])
            content[item["id"]] = sanitize_value(
                parsed_value,
                trail="$",
                non_finite_paths=non_finite_paths,
            )
            if non_finite_paths:
                normalizations.append({
                    "source_artifact_id": item["id"],
                    "source_path": rel,
                    "normalization": "non_finite_numeric_value_to_null",
                    "count": len(non_finite_paths),
                    "paths_sample": non_finite_paths[:25],
                    "paths_truncated": len(non_finite_paths) > 25,
                    "interpretation": (
                        "The source report contains NaN or infinite diagnostic values. "
                        "The normalized website index represents these as null (not measured/not finite); "
                        "no numeric value was imputed. The raw artifact copy is retained separately."
                    ),
                })
        except (OSError, UnicodeError, json.JSONDecodeError, csv.Error, ValueError) as exc:
            parse_errors.append(f"{rel}: {type(exc).__name__}: {exc}")
    return content, parse_errors, normalizations


def find_key_recursive(value: Any, key_name: str) -> Any:
    target = key_name.lower()
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() == target:
                return child
        for child in value.values():
            found = find_key_recursive(child, key_name)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = find_key_recursive(child, key_name)
            if found is not None:
                return found
    return None


def _dict_get_ci(mapping: Any, key: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    target = key.casefold()
    for actual, value in mapping.items():
        if str(actual).casefold() == target:
            return value
    return None


def _find_dict_key_recursive(value: Any, names: set[str]) -> Any:
    targets = {name.casefold() for name in names}
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).casefold() in targets and isinstance(child, dict):
                return child
        for child in value.values():
            found = _find_dict_key_recursive(child, names)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_dict_key_recursive(child, names)
            if found is not None:
                return found
    return None


def _has_test_metric(metrics: Any) -> bool:
    """Check for an actual test metric, not merely a report heading."""
    if not isinstance(metrics, dict):
        return False
    accepted = {"f1", "macro_f1", "test_f1", "roc_auc", "average_precision", "map", "accuracy"}
    return any(str(key).casefold() in accepted and value is not None for key, value in metrics.items())


def _verify_adaptive_comparison(raw: Any, experiment_key: str | None = None) -> tuple[bool, list[str]]:
    """Recognize the Phase-8 suite schema or a family comparison.json schema."""
    if not isinstance(raw, dict):
        return False, []

    candidate = raw
    if experiment_key:
        results = _dict_get_ci(raw, "results")
        candidate = _dict_get_ci(results, experiment_key)
        if not isinstance(candidate, dict):
            # Some reports are already the individual experiment object.
            candidate = raw if _dict_get_ci(raw, "status") is not None else None
    if not isinstance(candidate, dict):
        return False, []

    status = _dict_get_ci(candidate, "status")
    if isinstance(status, str) and status.casefold() not in {"completed", "complete", "success", "succeeded"}:
        return False, ["status"]

    original = _dict_get_ci(candidate, "original") or _dict_get_ci(candidate, "baseline")
    protected = (
        _dict_get_ci(candidate, "protected")
        or _dict_get_ci(candidate, "adaptive")
        or _dict_get_ci(candidate, "protected_adaptive")
    )
    if not isinstance(original, dict) or not isinstance(protected, dict):
        # Also accept explicitly named flat test metrics in a comparison report.
        flat_keys = {str(key).casefold() for key in candidate}
        has_original = any(key in flat_keys for key in {"original_test_f1", "baseline_test_f1", "original_f1"})
        has_protected = any(key in flat_keys for key in {"protected_test_f1", "adaptive_test_f1", "protected_f1"})
        if has_original and has_protected:
            return True, ["original_test_metric", "protected_test_metric"]
        return False, ["original", "protected"]

    original_test = (
        _dict_get_ci(original, "test")
        or _dict_get_ci(original, "test_metrics")
        or _dict_get_ci(original, "test_classification")
        or original
    )
    protected_test = (
        _dict_get_ci(protected, "test")
        or _dict_get_ci(protected, "test_metrics")
        or _dict_get_ci(protected, "test_classification")
        or protected
    )
    verified = []
    if _has_test_metric(original_test):
        verified.append("original_test_metric")
    if _has_test_metric(protected_test):
        verified.append("protected_test_metric")
    return len(verified) == 2, verified if verified else ["test_metrics"]


def classify_evidence(content: dict[str, Any]) -> dict[str, Any]:
    """Verify family evidence against the actual integration and Phase-8 schemas.

    The three-family integration supplies stylometric/metadata/temporal evidence.
    The Phase-8 adaptive suite supplies behavioural/multimodal/IC evidence. The
    individual comparison.json files are also accepted as corroborating sources.
    This is a structural provenance check, not an independent scientific audit.
    """
    three = content.get("three_family_adaptive_evidence")
    suite = content.get("phase8_adaptive_suite")
    family_specs = {
        "stylometric": {
            "kind": "integration_field",
            "source_ids": ["three_family_adaptive_evidence"],
            "fields": ["stylometric_adaptive_test_f1"],
        },
        "metadata": {
            "kind": "metadata_integration",
            "source_ids": ["three_family_adaptive_evidence"],
            "fields": ["metadata_models_verified", "metadata_epsilons_verified"],
        },
        "temporal": {
            "kind": "temporal_integration",
            "source_ids": ["three_family_adaptive_evidence"],
            "fields": ["temporal_profiles_verified"],
        },
        "behavioural": {
            "kind": "adaptive_comparison",
            "source_ids": ["behavioural_adaptive_comparison", "phase8_adaptive_suite"],
            "experiment_key": "behavioural_continuous",
        },
        "cross_platform": {
            "kind": "adaptive_comparison",
            "source_ids": ["unrestricted_ic_adaptive_comparison", "phase8_adaptive_suite"],
            "experiment_key": "unrestricted_ic_linksocial",
        },
        "multimodal": {
            "kind": "adaptive_comparison",
            "source_ids": ["multimodal_adaptive_comparison", "phase8_adaptive_suite"],
            "experiment_key": "multimodal_embeddings",
        },
    }

    statuses: dict[str, Any] = {}
    for family, spec in family_specs.items():
        verified_fields: list[str] = []
        used_source: str | None = None
        missing_fields: list[str] = []

        if spec["kind"] == "integration_field":
            raw = three
            fields = spec["fields"]
            verified_fields = [field for field in fields if find_key_recursive(raw, field) is not None]
            missing_fields = [field for field in fields if field not in verified_fields]
            if raw is not None:
                used_source = "three_family_adaptive_evidence"
            ok = not missing_fields

        elif spec["kind"] == "metadata_integration":
            raw = three
            verified_fields = []
            model_count = find_key_recursive(raw, "metadata_models_verified")
            epsilons = find_key_recursive(raw, "metadata_epsilons_verified")
            if isinstance(model_count, (int, float)) and model_count > 0:
                verified_fields.append("metadata_models_verified")
            if isinstance(epsilons, list) and {str(v) for v in epsilons} >= {"0.5", "1", "2"}:
                verified_fields.append("metadata_epsilons_verified")
            missing_fields = [field for field in spec["fields"] if field not in verified_fields]
            if raw is not None:
                used_source = "three_family_adaptive_evidence"
            ok = not missing_fields

        elif spec["kind"] == "temporal_integration":
            raw = three
            profiles = find_key_recursive(raw, "temporal_profiles_verified")
            if isinstance(profiles, list) and {str(v).casefold() for v in profiles} >= {"mild", "moderate", "strong"}:
                verified_fields = ["temporal_profiles_verified"]
            missing_fields = [field for field in spec["fields"] if field not in verified_fields]
            if raw is not None:
                used_source = "three_family_adaptive_evidence"
            ok = not missing_fields

        else:
            ok = False
            for source_id in spec["source_ids"]:
                raw = content.get(source_id)
                if raw is None:
                    continue
                valid, fields = _verify_adaptive_comparison(raw, spec["experiment_key"] if source_id == "phase8_adaptive_suite" else None)
                if valid:
                    ok = True
                    used_source = source_id
                    verified_fields = fields
                    break
                missing_fields = fields
            if not ok and suite is not None:
                # Keep the failure diagnostic specific and inspectable.
                used_source = "phase8_adaptive_suite"

        statuses[family] = {
            "evidence_status": "source_fields_verified" if ok else ("source_present_fields_unverified" if used_source else "source_artifact_missing"),
            "source_artifact_id": used_source,
            "verified_fields": verified_fields,
            "missing_expected_fields": missing_fields,
            "interpretation": (
                "The expected family-specific adaptive-evaluation structure was found. This structural check does not imply that the protector succeeded; task and metric qualifications still apply."
                if ok else
                "A candidate report may exist, but the expected adaptive comparison structure was not verified. Inspect the source artifact; do not infer a numerical result."
            ),
        }

    return {
        "coverage_statement": "Six family-specific adaptive-evaluation sources are checked across the three-family integration and Phase-8 adaptive suite. Protocols are heterogeneous and must not be pooled.",
        "families": statuses,
        "limitations": [
            "Family evidence uses different datasets, attacker architectures and metrics.",
            "Adaptive evaluation means an attacker is trained on protected training data and evaluated on protected test data; frozen transfer is separate.",
            "Structural verification establishes source/report presence, not protection effectiveness or cross-family comparability.",
        ],
    }


def build_schema() -> dict[str, Any]:
    # The schema is intentionally permissive for source-native nested reports,
    # while enforcing the stable top-level bundle contract.
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://amipo.invalid/schemas/amipo-research.schema.json",
        "title": "AMIPO Research Portal Data",
        "type": "object",
        "required": ["schema_version", "generated_at_utc", "project", "sections", "artifacts", "missing_sources", "warnings", "source_data_normalizations", "publication_status"],
        "properties": {
            "schema_version": {"type": "string"},
            "exporter_version": {"type": "string"},
            "generated_at_utc": {"type": "string", "format": "date-time"},
            "project": {"type": "object"},
            "sections": {"type": "object"},
            "artifacts": {"type": "array", "items": {"type": "object"}},
            "missing_sources": {"type": "array", "items": {"type": "object"}},
            "warnings": {"type": "array", "items": {"type": "string"}},
            "source_data_normalizations": {"type": "array", "items": {"type": "object"}},
            "publication_status": {"type": "string", "enum": ["ready", "ready_with_warnings", "incomplete", "blocked"]},
        },
        "additionalProperties": True,
    }


def validate_contract(data: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Research JSON root must be an object."]
    required = ("schema_version", "generated_at_utc", "project", "sections", "artifacts", "missing_sources", "warnings", "source_data_normalizations", "publication_status")
    for key in required:
        if key not in data:
            errors.append(f"Missing required top-level property: {key}")
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Unsupported schema_version: {data.get('schema_version')!r}")
    if not isinstance(data.get("project"), dict):
        errors.append("project must be an object")
    if not isinstance(data.get("sections"), dict):
        errors.append("sections must be an object")
    if not isinstance(data.get("artifacts"), list):
        errors.append("artifacts must be an array")
    if not isinstance(data.get("missing_sources"), list):
        errors.append("missing_sources must be an array")
    if not isinstance(data.get("warnings"), list):
        errors.append("warnings must be an array")
    if not isinstance(data.get("source_data_normalizations"), list):
        errors.append("source_data_normalizations must be an array")
    # Disallow NaN/Infinity anywhere. JSON standard does not define them.
    def visit(value: Any, trail: str = "$:") -> None:
        if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
            errors.append(f"Non-finite numeric value at {trail}")
        elif isinstance(value, dict):
            for k, v in value.items():
                visit(v, f"{trail}.{k}")
        elif isinstance(value, list):
            for i, v in enumerate(value):
                visit(v, f"{trail}[{i}]")
    visit(data)
    return errors


def strict_json_compatibility(path: Path) -> tuple[bool, str | None]:
    """Return whether a JSON source is RFC-compatible (notably, no NaN/Infinity)."""
    if path.suffix.lower() != ".json":
        return True, None
    try:
        text = path.read_text(encoding="utf-8")
        def reject_constant(token: str) -> None:
            raise ValueError(f"non-standard JSON numeric token {token}")
        json.loads(text, parse_constant=reject_constant)
        return True, None
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return False, str(exc)


def make_artifact_record(item: dict[str, Any], root: Path, output_rel: str) -> dict[str, Any]:
    path: Path = item["path"]
    rel = repo_relative(path, root)
    bundle_path = f"artifacts/{rel}"
    mime, _ = mimetypes.guess_type(path.name)
    public_bytes, redactions = public_artifact_bytes(path)
    strict_json_ok, strict_json_note = strict_json_compatibility(path)
    return {
        "id": item["id"],
        "category": item["category"],
        "description": item["description"],
        "source_path": rel,
        "public_path": bundle_path,
        "download_url": f"/data/amipo/{bundle_path}",
        "format": path.suffix.lower().lstrip("."),
        "media_type": mime or "application/octet-stream",
        "size_bytes": len(public_bytes),
        "source_size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(public_bytes).hexdigest(),
        "source_sha256": sha256_file(path),
        "preserved_as_source_bytes": not bool(redactions),
        "redactions_applied": redactions,
        "redaction_policy": "Only machine-local absolute path prefixes may be masked; research metric values and record content are unchanged.",
        "strict_json_parseable": strict_json_ok if path.suffix.lower() == ".json" else None,
        "raw_preview_mode": ("json" if strict_json_ok else "text") if path.suffix.lower() == ".json" else "text",
        "raw_format_note": strict_json_note if path.suffix.lower() == ".json" and not strict_json_ok else None,
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(payload, encoding="utf-8")
    os.replace(temp, path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def bundle_readme(project_name: str, count: int) -> str:
    return f"""# AMIPO Research Portal Data Bundle

This directory is generated by `scripts/export_amipo_research_portal.py`.

- Project: {project_name}
- Raw report artifacts copied: {count}
- Website data contract: `{JSON_NAME}`
- Schema: `{SCHEMA_NAME}`
- Artifact hashes and source paths: `{MANIFEST_NAME}`

## Contents

`{JSON_NAME}` is the normalized navigation/index JSON used by the Next.js website.
`artifacts/` contains approved report-oriented source files in their original formats
and with their repository-relative directory structure preserved. Machine-local
absolute path prefixes (for example `/home/<user>` or `/mnt/data`) are masked in
the public copies; metric values and result records are not changed. The manifest
contains source and published SHA-256 checksums and records any redactions.

If a source JSON contains non-standard `NaN`/`Infinity` numeric tokens, its raw
artifact copy is retained and marked `raw_preview_mode: "text"`. The normalized
website index represents these non-finite diagnostic values as `null` and records
the affected field paths in `source_data_normalizations`; no replacement metric is
imputed. The technical page should render these fields as “Not finite / unavailable”.

The raw artifact collection intentionally excludes datasets, profile-level rows,
record-level predictions, embeddings, model checkpoints, archives, backups and
credentials. It is a technical-results library, not a redistribution of raw source
datasets or model internals.

## Refresh

From `Version-2a`:

```bash
python3 scripts/export_amipo_research_portal.py --project-root .
```

Check whether committed output is current:

```bash
python3 scripts/export_amipo_research_portal.py --project-root . --check
```

Do not edit generated files manually. Update source research artifacts, rerun the
exporter, review the manifest, then commit the whole `reports/webview/publish/`
directory.
"""


def collect_run_ids(value: Any) -> list[str]:
    """Extract explicit run identifiers from a pipeline manifest without guessing."""
    found: set[str] = set()
    preferred_keys = {"run_id", "experiment_run_id", "experiment_id", "run_identifier"}
    pattern = re.compile(r"^20\d{6}_\d{6}$")

    def visit(node: Any, key: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                visit(v, str(k).lower())
        elif isinstance(node, list):
            for item in node:
                visit(item, key)
        elif isinstance(node, (str, int)):
            text = str(node).strip()
            if key in preferred_keys and text:
                found.add(text)
            elif pattern.fullmatch(text):
                found.add(text)

    visit(value)
    return sorted(found)


def build_bundle(root: Path, output: Path, strict: bool = False) -> tuple[dict[str, Any], list[str]]:
    output_rel = repo_relative(output, root)
    artifacts, missing, warnings = discover(root)
    if any("Conflicting candidates" in w for w in warnings):
        warnings.append("At least one source-artifact candidate set contains conflicting versions; review canonical precedence.")
    parsed, parse_errors, source_data_normalizations = load_structured_sources(artifacts, root)
    errors = list(parse_errors)
    if source_data_normalizations:
        for item in source_data_normalizations:
            warnings.append(
                f"Normalized {item['count']} non-finite numeric value(s) to null in "
                f"{item['source_path']} for strict JSON serialization; raw artifact copy retained."
            )
    total_bytes = sum(item["path"].stat().st_size for item in artifacts)
    if total_bytes > MAX_BUNDLE_BYTES:
        errors.append(
            f"Approved artifacts total {total_bytes / (1024 * 1024):.1f} MiB, "
            f"exceeding the {MAX_BUNDLE_BYTES // (1024 * 1024)} MiB bundle limit. "
            "Narrow the allowlist rather than copying large generated files."
        )
    records = [make_artifact_record(item, root, output_rel) for item in artifacts]

    by_category: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_category.setdefault(rec["category"], []).append(rec)

    # Build a category-to-source-data mapping without transforming source-native
    # metric values. The frontend can render typed views and link to raw files.
    adaptive_artifact_ids = {
        rec["id"] for rec in records if rec["category"] == "adaptive_evaluation"
    }
    sections: dict[str, Any] = {
        "adaptive_evaluations": {
            "family_coverage": classify_evidence(parsed),
            "source_data": {key: value for key, value in parsed.items() if key in adaptive_artifact_ids},
            "artifacts": by_category.get("adaptive_evaluation", []),
        },
        "published_baselines": {
            "source_data": {
                key: value for key, value in parsed.items()
                if key == "published_baseline_summary" or key.startswith("published_baseline_report_")
            },
            "artifacts": by_category.get("published_baselines", []),
            "research_reports": by_category.get("research_report", []),
            "evidence_rule": "Published-method-inspired adaptations are not exact reproductions; retain per-method evidence tiers and limitations.",
        },
        "integrated_leakage_index": {
            "source_data": {
                key: value for key, value in parsed.items()
                if key.startswith("ili_") or key in {"pre_protection_ili", "pre_protection_family_scores"}
            },
            "artifacts": by_category.get("integrated_leakage_index", []),
            "interpretation_rule": "Use canonical ILI outputs only. Do not recompute ILI in the website or substitute historical equal-weight results.",
        },
        "protector_evaluations": {
            "source_data": {key: value for key, value in parsed.items() if key in ({rec["id"] for rec in records if rec["category"] == "protector_evaluation"} | {"temporal_matp_v3_comparison"})},
            "artifacts": by_category.get("protector_evaluation", []) + [rec for rec in records if rec["id"] == "temporal_matp_v3_comparison"],
        },
        "downstream_utility": {
            "source_data": {
                key: value for key, value in parsed.items()
                if key in {"final_utility_report", "phase8_utility_summary", "final_utility_interpretation"}
            },
            "artifacts": by_category.get("downstream_utility", []),
        },
        "statistical_validation": {
            "source_data": parsed.get("statistical_validation_report"),
            "artifacts": by_category.get("statistical_validation", []),
            "interpretation_rule": "Five seeds share a fixed split. Do not describe confidence intervals excluding zero as globally significant when Holm correction does not support that claim.",
        },
        "baseline_evaluation": {
            "source_data": parsed.get("phase4_attacker_evaluation"),
            "artifacts": by_category.get("baseline_evaluation", []),
        },
        "experiment_runs": {
            "source_data": parsed.get("pipeline_run_manifest"),
            "artifacts": by_category.get("experiment_run", []),
        },
        "methodology_configuration": {
            "source_data": parsed.get("ili_methodology_config"),
            "artifacts": by_category.get("methodology_configuration", []),
        },
    }

    # Report data availability; never manufacture counts or metrics to fill gaps.
    present_keys = set(parsed)
    required_for_overview = [
        "three_family_adaptive_evidence", "ili_scenario_comparison",
        "phase8_adaptive_suite",
    ]
    completeness = {
        key: ("present" if key in present_keys else "missing")
        for key in required_for_overview
    }
    project = {
        "name": "AMIPO",
        "version": "Version-2a",
        "experiment_run_ids": collect_run_ids(parsed.get("pipeline_run_manifest")),
        "source_repository_path": "Version-2a",
        "source_git": git_metadata(root, output_rel),
        "evidence_completeness": completeness,
        "adaptive_family_count_with_structural_fields_verified": sum(
            v["evidence_status"] == "source_fields_verified"
            for v in classify_evidence(parsed)["families"].values()
        ),
        "adaptive_family_count_total": 6,
    }
    data = {
        "schema_version": SCHEMA_VERSION,
        "exporter_version": EXPORTER_VERSION,
        "generated_at_utc": utc_now(),
        "project": project,
        "sections": sections,
        "artifacts": records,
        "missing_sources": missing,
        "warnings": warnings,
        "errors": errors,
        "source_data_normalizations": source_data_normalizations,
        "publication_status": (
            "blocked" if errors else
            "incomplete" if any(m["id"] in {"phase8_adaptive_suite", "three_family_adaptive_evidence", "ili_scenario_comparison"} for m in missing) else
            "ready_with_warnings" if warnings or missing else "ready"
        ),
        "publication_policy": {
            "raw_artifact_policy": "Allowlisted report-oriented result files are copied in their original formats; machine-local absolute path prefixes are masked in public copies while research values and record content remain unchanged.",
            "path_redaction_policy": "Machine-specific home/data prefixes only; source and public checksums are both recorded.",
            "excluded_content": [
                "raw datasets and user/profile/event-level rows",
                "record-level predictions and embeddings",
                "model checkpoints and serialized estimators",
                "archives, backups, caches and virtual environments",
                "credentials and private keys",
            ],
            "source_artifacts_are_authoritative": True,
            "website_must_not_recalculate_metrics": True,
            "non_finite_source_numbers": "Non-finite numeric values in the normalized website JSON are represented as null and listed in source_data_normalizations; raw artifact files remain available separately.",
        },
    }

    validation_errors = validate_contract(data)
    errors.extend(validation_errors)
    data["errors"] = errors
    if errors:
        data["publication_status"] = "blocked"
    elif any(m["id"] in {"phase8_adaptive_suite", "three_family_adaptive_evidence", "ili_scenario_comparison"} for m in missing):
        data["publication_status"] = "incomplete"
    elif warnings or missing:
        data["publication_status"] = "ready_with_warnings"
    else:
        data["publication_status"] = "ready"
    if strict:
        required_missing = [m for m in missing if m["id"] in {"phase8_adaptive_suite", "three_family_adaptive_evidence", "ili_scenario_comparison"}]
        if required_missing:
            errors.append("Strict mode: core Phase 8 suite, three-family adaptive integration and current ILI scenario CSV must be present.")
        if parse_errors:
            errors.append("Strict mode: one or more source artifacts could not be parsed.")
        if any("Conflicting candidates" in w for w in warnings):
            errors.append("Strict mode: conflicting candidate source artifacts must be resolved.")
        data["errors"] = errors
        if errors:
            data["publication_status"] = "blocked"

    return {"data": data, "records": records, "parsed": parsed, "errors": errors, "warnings": warnings, "missing": missing}, errors


def safe_remove_old_generated_artifacts(output: Path) -> None:
    """Remove only the old generated `artifacts/` directory within the bundle."""
    artifacts_dir = output / "artifacts"
    if artifacts_dir.exists():
        if artifacts_dir.is_symlink() or not artifacts_dir.is_dir():
            raise RuntimeError(f"Refusing to replace unsafe artifacts path: {artifacts_dir}")
        shutil.rmtree(artifacts_dir)


def write_bundle(root: Path, output: Path, result: dict[str, Any]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    safe_remove_old_generated_artifacts(output)
    records = result["records"]
    for item, record in zip(result["artifact_items"], records):
        source: Path = item["path"]
        rel = record["public_path"].removeprefix("artifacts/")
        target = output / "artifacts" / Path(*PurePosixPath(rel).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        public_bytes, _ = public_artifact_bytes(source)
        target.write_bytes(public_bytes)
        if sha256_file(target) != record["sha256"]:
            raise RuntimeError(f"Copied artifact checksum mismatch: {record['source_path']}")

    write_json(output / JSON_NAME, result["data"])
    write_json(output / SCHEMA_NAME, build_schema())
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": result["data"]["generated_at_utc"],
        "source_commit": result["data"]["project"]["source_git"]["source_commit"],
        "artifact_count": len(records),
        "artifacts": records,
        "missing_sources": result["missing"],
        "warnings": result["warnings"],
        "errors": result["errors"],
        "source_data_normalizations": result["data"].get("source_data_normalizations", []),
    }
    write_json(output / MANIFEST_NAME, manifest)
    write_text(output / README_NAME, bundle_readme("AMIPO Version-2a", len(records)))


def check_bundle(root: Path, output: Path, strict: bool = False) -> tuple[bool, list[str]]:
    problems: list[str] = []
    json_path = output / JSON_NAME
    schema_path = output / SCHEMA_NAME
    manifest_path = output / MANIFEST_NAME
    if not json_path.is_file() or not schema_path.is_file() or not manifest_path.is_file():
        return False, [f"Bundle incomplete; expected {JSON_NAME}, {SCHEMA_NAME}, and {MANIFEST_NAME} in {output}"]
    try:
        data = read_json(json_path)
        manifest = read_json(manifest_path)
        schema = read_json(schema_path)
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"Bundle JSON is malformed: {exc}"]
    problems.extend(validate_contract(data))
    if schema.get("properties", {}).get("schema_version", {}).get("type") != "string":
        problems.append("Schema file does not match the expected contract.")
    current_artifacts, missing, warnings = discover(root)
    current_by_source = {repo_relative(item["path"], root): item for item in current_artifacts}
    old_records = manifest.get("artifacts", [])
    old_by_source = {item.get("source_path"): item for item in old_records if isinstance(item, dict)}

    for rel, item in current_by_source.items():
        expected_source = sha256_file(item["path"])
        record = old_by_source.get(rel)
        if not record:
            problems.append(f"New source artifact not exported: {rel}")
            continue
        if record.get("source_sha256", record.get("sha256")) != expected_source:
            problems.append(f"Stale exported source artifact: {rel}")
        public_rel = record.get("public_path")
        copied = output / str(public_rel)
        if not copied.is_file():
            problems.append(f"Copied raw artifact missing: {public_rel}")
        elif sha256_file(copied) != record.get("sha256"):
            problems.append(f"Published artifact checksum mismatch: {public_rel}")
    for rel in old_by_source:
        if rel not in current_by_source:
            problems.append(f"Previously exported source artifact is no longer discoverable: {rel}")
    if data.get("missing_sources") != manifest.get("missing_sources"):
        problems.append("Research JSON and artifact manifest disagree about missing source artifacts.")
    if data.get("artifacts") != manifest.get("artifacts"):
        problems.append("Research JSON artifact index differs from artifact-manifest.json.")
    # Reconstruct normalized source sections from current files and compare them
    # with the committed JSON. This catches manual edits or stale parsed metrics,
    # not just stale copied raw files. Generated timestamps and Git metadata are
    # intentionally excluded from this comparison.
    try:
        current_result, _ = build_bundle(root, output, strict=False)
        current_data = current_result["data"]
        if data.get("sections") != current_data.get("sections"):
            problems.append("Research JSON sections are stale or were edited; regenerate the bundle.")
        if data.get("project", {}).get("evidence_completeness") != current_data.get("project", {}).get("evidence_completeness"):
            problems.append("Research JSON evidence-completeness flags are stale.")
        if data.get("project", {}).get("experiment_run_ids") != current_data.get("project", {}).get("experiment_run_ids"):
            problems.append("Research JSON experiment run IDs are stale.")
        if data.get("publication_status") != current_data.get("publication_status"):
            problems.append("Research JSON publication status is stale.")
        if data.get("errors") != current_data.get("errors"):
            problems.append("Research JSON error list differs from the current source parse/validation state.")
        if data.get("source_data_normalizations", []) != current_data.get("source_data_normalizations", []):
            problems.append("Research JSON non-finite-source normalization metadata is stale.")
    except Exception as exc:
        problems.append(f"Could not reconstruct source data for freshness check: {type(exc).__name__}: {exc}")
    if strict:
        required_missing = [m for m in missing if m["id"] in {"phase8_adaptive_suite", "three_family_adaptive_evidence", "ili_scenario_comparison"}]
        if required_missing:
            problems.append("Strict check failed: core Phase 8 suite, three-family adaptive integration or current ILI scenario CSV is missing.")
        if data.get("errors"):
            problems.append("Strict check failed: the committed research JSON contains source parsing or schema errors.")
        if data.get("publication_status") == "blocked":
            problems.append("Strict check failed: publication_status is blocked.")
    return not problems, problems


def print_summary(result: dict[str, Any], output: Path) -> None:
    data = result["data"]
    print("AMIPO publication bundle")
    print("------------------------")
    required_missing = [m for m in result["missing"] if not m["reason"].startswith("optional source artifact not found")]
    optional_missing = [m for m in result["missing"] if m["reason"].startswith("optional source artifact not found")]
    print(f"Artifacts copied: {len(result['records'])}")
    print(f"Required sources missing/rejected: {len(required_missing)}")
    print(f"Optional source files not present: {len(optional_missing)}")
    print(f"Warnings: {len(result['warnings'])}")
    print(f"Errors: {len(result['errors'])}")
    print(f"Adaptive family structural fields verified: {data['project']['adaptive_family_count_with_structural_fields_verified']}/6")
    family_statuses = data.get("sections", {}).get("adaptive_evaluations", {}).get("family_coverage", {}).get("families", {})
    for family in ("stylometric", "metadata", "temporal", "behavioural", "cross_platform", "multimodal"):
        detail = family_statuses.get(family, {})
        status = detail.get("evidence_status", "not_checked")
        source = detail.get("source_artifact_id") or "no source selected"
        missing_fields = detail.get("missing_expected_fields") or []
        suffix = f"; missing structure: {', '.join(missing_fields)}" if missing_fields else ""
        print(f"  FAMILY {family}: {status} [{source}]{suffix}")
    normalization_count = sum(
        int(item.get("count", 0))
        for item in data.get("source_data_normalizations", [])
        if item.get("normalization") == "non_finite_numeric_value_to_null"
    )
    if normalization_count:
        print(f"Source diagnostics normalized to null (no imputation): {normalization_count}")
    for item in required_missing:
        print(f"  REQUIRED [{item['id']}]: {item['reason']}")
    if optional_missing:
        print("  Optional files not present are listed in artifact-manifest.json; they are not treated as failed experiments.")
    for warning in result["warnings"]:
        print(f"  WARNING: {warning}")
    for error in result["errors"]:
        print(f"  ERROR: {error}")
    print(f"Output: {output}")
    print("No experiments or protectors were executed.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".", help="Version-2a project root")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, help=f"Bundle directory, relative to project root (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--check", action="store_true", help="Validate that the committed bundle matches current source artifacts; do not write")
    parser.add_argument("--strict", action="store_true", help="Fail if mandatory adaptive/ILI sources are missing or parsing errors occur")
    parser.add_argument("--list-sources", action="store_true", help="List allowlisted source artifacts that would be exported")
    args = parser.parse_args(argv)

    root = Path(args.project_root).expanduser().resolve()
    if not root.is_dir():
        print(f"ERROR: project root does not exist: {root}", file=sys.stderr)
        return 2
    output = (root / args.output_dir).resolve()
    try:
        output.relative_to(root)
    except ValueError:
        print("ERROR: output directory must be inside the project root.", file=sys.stderr)
        return 2
    if output == root:
        print("ERROR: output directory cannot be the project root.", file=sys.stderr)
        return 2
    if any(part in DENIED_PATH_PARTS for part in output.relative_to(root).parts):
        print("ERROR: output directory is inside a blocked directory.", file=sys.stderr)
        return 2

    if args.check:
        ok, problems = check_bundle(root, output, strict=args.strict)
        if ok:
            print("PASS: publication bundle is current with all discovered source artifacts.")
            return 0
        print("FAIL: publication bundle needs regeneration or review:", file=sys.stderr)
        for problem in problems:
            print(f" - {problem}", file=sys.stderr)
        return 1

    artifacts, missing, warnings = discover(root)
    if args.list_sources:
        for item in artifacts:
            print(f"{item['category']:26s} {repo_relative(item['path'], root)}")
        print(f"\n{len(artifacts)} source artifacts approved; {len(missing)} expected/optional sources not found.")
        for item in missing:
            print(f"MISSING [{item['id']}]: {item['reason']}")
        return 0

    result, errors = build_bundle(root, output, strict=args.strict)
    # Preserve the discovered source list for the copier.
    result["artifact_items"] = artifacts
    if any("exceeding the" in error for error in errors):
        print_summary(result, output)
        return 1
    if errors and args.strict:
        print_summary(result, output)
        return 1
    write_bundle(root, output, result)
    print_summary(result, output)
    print(f"Website JSON: {output / JSON_NAME}")
    print(f"Raw artifacts: {output / 'artifacts'}")
    print(f"Manifest: {output / MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
