#!/usr/bin/env python3
"""AMIPO Version-2a Phase 4-9 orchestrator.

Safe defaults:
- Phase 4 attacker training is not run; existing models/results are inventoried.
- Phase 6 protector generation is not run; existing protected artifacts are inventoried.
- Phase 5 full ILI is gated because its inputs require provenance compatibility checks.
- Evaluation stages run only when explicitly selected and all declared inputs exist.
- Existing outputs are never overwritten unless --force is explicitly supplied.

This runner orchestrates existing project scripts; it does not reimplement research methods.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "amipo_pipeline_v2.json"


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config() -> dict[str, Any]:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    ids = [s["id"] for s in cfg["stages"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate stage IDs in config")
    known = set(ids)
    for stage in cfg["stages"]:
        unknown = set(stage.get("depends_on", [])) - known
        if unknown:
            raise ValueError(f"{stage['id']} has unknown dependencies: {sorted(unknown)}")
    return cfg


def topo(stages: list[dict[str, Any]], selected: set[str]) -> list[dict[str, Any]]:
    by_id = {s["id"]: s for s in stages}
    result: list[dict[str, Any]] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(sid: str) -> None:
        if sid in visited:
            return
        if sid in visiting:
            raise ValueError(f"Dependency cycle at {sid}")
        visiting.add(sid)
        for dep in by_id[sid].get("depends_on", []):
            visit(dep)
        visiting.remove(sid)
        visited.add(sid)
        if sid in selected:
            result.append(by_id[sid])

    for sid in selected:
        visit(sid)
    return result


def expand_command(command: list[str]) -> list[str]:
    return [sys.executable if x == "{python}" else x for x in command]


def stage_status(stage: dict[str, Any]) -> tuple[list[str], list[str]]:
    missing_inputs = [p for p in stage.get("requires", []) if not (ROOT / p).exists()]
    existing_outputs = [p for p in stage.get("outputs", []) if (ROOT / p).exists()]
    return missing_inputs, existing_outputs


def artifact_inventory(cfg: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {"phases": {}}
    for phase in cfg["phase_checks"]:
        entries = []
        for rel in phase["artifacts"]:
            p = ROOT / rel
            entries.append({"path": rel, "exists": p.exists(), "sha256": sha256(p) if p.is_file() else None})
        report["phases"][str(phase["phase"])] = {
            "name": phase["name"],
            "artifacts": entries,
            "present": sum(x["exists"] for x in entries),
            "total": len(entries),
        }
    return report


def make_report(run_dir: Path, manifest: dict[str, Any], inventory: dict[str, Any]) -> Path:
    path = run_dir / "phase4_9_report.md"
    lines = [
        "# AMIPO Version-2a — Phase 4–9 Pipeline Report",
        "",
        f"- Run ID: `{manifest['run_id']}`",
        f"- Mode: `{manifest['mode']}`",
        f"- Status: **{manifest['status']}**",
        f"- Started: {manifest['started_at']}",
        f"- Finished: {manifest.get('finished_at', 'in progress')}",
        "",
        "## Stage execution",
        "",
        "| Phase | Stage | Status | Duration (s) |",
        "|---:|---|---|---:|",
    ]
    for s in manifest.get("stages", []):
        lines.append(f"| {s.get('phase', '?')} | `{s['id']}` | `{s['status']}` | {s.get('duration_seconds', '')} |")
    lines += ["", "## Existing artifact inventory", ""]
    for phase, info in inventory["phases"].items():
        lines.append(f"### Phase {phase}: {info['name']} — {info['present']}/{info['total']} present")
        for a in info["artifacts"]:
            mark = "[x]" if a["exists"] else "[ ]"
            lines.append(f"- {mark} `{a['path']}`")
    lines += ["", "## Interpretation", "",
              "Artifact presence is an inventory result, not proof that an experiment is methodologically valid.",
              "Review input hashes, split/pair provenance, model configuration, and evaluation compatibility before claiming completion.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="Run/inventory AMIPO phases 4–9 safely")
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("validate", help="Check declared Phase 1–3 prerequisites and Phase 4–9 artifacts")
    sub.add_parser("plan", help="Show stages that would be considered")
    run = sub.add_parser("run", help="Execute eligible stages")
    run.add_argument("--mode", choices=["safe", "full", "resume"], default="safe")
    run.add_argument("--only", action="append", help="Stage ID; may be repeated")
    run.add_argument("--allow-attacker-training", action="store_true")
    run.add_argument("--allow-protector-reruns", action="store_true")
    run.add_argument("--allow-adaptive-training", action="store_true")
    run.add_argument("--allow-full-ili", action="store_true")
    run.add_argument("--force", action="store_true", help="Permit writing over declared existing outputs")
    run.add_argument("--continue-on-error", action="store_true")
    sub.add_parser("report", help="Regenerate report from latest successful/complete manifest")
    args = ap.parse_args()

    cfg = load_config()
    inventory = artifact_inventory(cfg)
    run_root = ROOT / cfg.get("log_dir", "results/pipeline_runs")
    run_root.mkdir(parents=True, exist_ok=True)

    if args.action == "validate":
        print("AMIPO Phase 4–9 preflight (Phases 1–3 are prerequisites, not rerun stages)\n")
        errors = 0
        for item in cfg["preflight"]:
            p = ROOT / item
            status = "OK" if p.exists() else "MISSING"
            print(f"[{status}] {item}")
            errors += int(not p.exists())
        print("\nArtifact inventory:")
        for phase, info in inventory["phases"].items():
            missing = [a["path"] for a in info["artifacts"] if not a["exists"]]
            print(f"Phase {phase} {info['name']}: {info['present']}/{info['total']} present")
            for p in missing:
                print(f"  MISSING: {p}")
        print(f"\nPreflight missing prerequisites: {errors}")
        return 1 if errors else 0

    if args.action == "report":
        manifests = sorted(run_root.glob("*/run_manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not manifests:
            raise SystemExit("No pipeline manifests found.")
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
        out = make_report(manifests[0].parent, manifest, inventory)
        print(out.relative_to(ROOT))
        return 0

    stages = cfg["stages"]
    by_id = {s["id"]: s for s in stages}
    if args.action == "plan":
        selected = {s["id"] for s in stages if s.get("default_selected", False)}
        ordered = topo(stages, selected)
        print("AMIPO Phase 4–9 plan; no commands will execute.\n")
        for s in ordered:
            missing, existing = stage_status(s)
            print(f"P{s['phase']} {s['id']} [{s['kind']}]")
            print(f"  command: {shlex.join(expand_command(s.get('command', []))) or '(inventory only)'}")
            print(f"  missing inputs: {missing or 'none'}")
            print(f"  existing outputs: {existing or 'none'}")
            print(f"  default: {'selected' if s.get('default_selected') else 'not selected'}")
        print("\nTraining/protection/full-ILI stages require explicit opt-in flags.")
        return 0

    # Stage selection. Safe mode selects evaluations and inventories only. Full mode
    # still respects explicit safety gates; it does not silently authorize retraining.
    if args.only:
        unknown = set(args.only) - set(by_id)
        if unknown:
            raise SystemExit(f"Unknown stage IDs: {sorted(unknown)}")
        selected_ids = set(args.only)
    else:
        selected_ids = {s["id"] for s in stages if s.get("default_selected", False)}
        if args.mode == "full":
            selected_ids |= {s["id"] for s in stages if s.get("full_mode_selected", False)}
    ordered = topo(stages, selected_ids)

    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = run_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "run.log"
    manifest_path = run_dir / "run_manifest.json"
    manifest: dict[str, Any] = {
        "project": cfg["project_name"], "run_id": run_id, "mode": args.mode,
        "started_at": dt.datetime.now().astimezone().isoformat(),
        "python": sys.executable, "python_version": sys.version,
        "root": str(ROOT), "stages": [], "inventory": inventory,
    }

    def log(message: str) -> None:
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")

    completed: dict[str, str] = {}
    failures = 0
    log(f"AMIPO Phase 4–9 | run={run_id} | mode={args.mode}")
    for stage in ordered:
        sid = stage["id"]
        entry: dict[str, Any] = {
            "id": sid, "phase": stage["phase"], "kind": stage["kind"],
            "description": stage["description"], "requires": stage.get("requires", []),
            "outputs": stage.get("outputs", []), "input_sha256": {
                p: sha256(ROOT / p) for p in stage.get("requires", [])
            },
        }
        missing, existing_outputs = stage_status(stage)
        bad_deps = [d for d in stage.get("depends_on", []) if completed.get(d) not in ("success", "verified", "inventory_only")]
        if missing or bad_deps:
            entry.update(status="blocked", missing_inputs=missing, unsatisfied_dependencies=bad_deps)
            log(f"[BLOCKED] {sid}: missing={missing}; dependencies={bad_deps}")
            manifest["stages"].append(entry); completed[sid] = "blocked"; failures += 1
            if not args.continue_on_error: break
            continue

        # Inventory-only stages assert presence and record hashes, never execute research code.
        if stage["kind"] == "inventory":
            absent_outputs = [p for p in stage.get("outputs", []) if not (ROOT / p).is_file()]
            entry["status"] = "verified" if not absent_outputs else "incomplete_inventory"
            entry["missing_outputs"] = absent_outputs
            entry["output_sha256_after"] = {p: sha256(ROOT / p) for p in stage.get("outputs", [])}
            log(f"[{entry['status'].upper()}] {sid}")
            manifest["stages"].append(entry); completed[sid] = entry["status"]
            if absent_outputs: failures += 1
            continue

        gate = stage.get("gate")
        allowed = (gate is None or
                   (gate == "attacker" and args.allow_attacker_training) or
                   (gate == "protector" and args.allow_protector_reruns) or
                   (gate == "adaptive" and args.allow_adaptive_training) or
                   (gate == "ili" and args.allow_full_ili))
        if not allowed:
            entry.update(status="blocked_by_safety_gate", required_flag=stage.get("required_flag"))
            log(f"[GATED] {sid}: requires {stage.get('required_flag')}")
            manifest["stages"].append(entry); completed[sid] = "blocked"
            failures += 1
            if not args.continue_on_error: break
            continue

        if existing_outputs and not args.force:
            entry.update(status="blocked_existing_outputs", existing_outputs=existing_outputs)
            log(f"[SAFEGUARD] {sid}: outputs already exist; not overwriting: {existing_outputs}")
            manifest["stages"].append(entry); completed[sid] = "blocked"
            failures += 1
            if not args.continue_on_error: break
            continue

        command = expand_command(stage.get("command", []))
        if not command:
            entry["status"] = "blocked_no_command"
            manifest["stages"].append(entry); completed[sid] = "blocked"; failures += 1
            continue
        entry["command"] = command
        log(f"[RUN] {sid}: {shlex.join(command)}")
        started = time.perf_counter()
        try:
            proc = subprocess.run(command, cwd=ROOT, check=False)
            entry["return_code"] = proc.returncode
            entry["duration_seconds"] = round(time.perf_counter() - started, 3)
            missing_outputs = [p for p in stage.get("outputs", []) if not (ROOT / p).is_file()]
            ok = proc.returncode == 0 and not missing_outputs
            entry["status"] = "success" if ok else "failed"
            if missing_outputs: entry["missing_outputs"] = missing_outputs
            entry["output_sha256_after"] = {p: sha256(ROOT / p) for p in stage.get("outputs", [])}
        except Exception as exc:
            entry.update(status="failed", error=repr(exc), duration_seconds=round(time.perf_counter() - started, 3))
        manifest["stages"].append(entry)
        completed[sid] = entry["status"]
        log(f"[{entry['status'].upper()}] {sid}")
        if entry["status"] != "success":
            failures += 1
            if not args.continue_on_error: break

    manifest["finished_at"] = dt.datetime.now().astimezone().isoformat()
    manifest["status"] = "success" if failures == 0 else "incomplete_or_failed"
    manifest["log_file"] = str(log_path.relative_to(ROOT))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report_path = make_report(run_dir, manifest, inventory)
    log(f"Manifest: {manifest_path.relative_to(ROOT)}")
    log(f"Report: {report_path.relative_to(ROOT)}")
    log(f"Final status: {manifest['status']}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
