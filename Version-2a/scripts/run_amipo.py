#!/usr/bin/env python3
"""Safe, dependency-aware AMIPO pipeline runner.

Protection and model-training stages are opt-in. Resume decisions are based on
recorded stage fingerprints and output hashes, not output existence alone.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, shlex, subprocess, sys, time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

def sha256(path: Path) -> str | None:
    if not path.is_file(): return None
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def load_config(config_path: Path):
    cfg=json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg.get("stages"), list):
        raise ValueError(f"{config_path}: expected a stages list.")
    for stage in cfg["stages"]:
        if not all(k in stage for k in ("id", "group", "enabled")):
            raise ValueError(
                f"{config_path}: stage {stage.get('id', '<unknown>')} lacks "
                "runner schema fields id/group/enabled; incompatible config."
            )
    ids=[s["id"] for s in cfg.get("stages",[])]
    if len(ids)!=len(set(ids)): raise ValueError("Duplicate stage IDs in pipeline config.")
    return cfg

def expand_command(command):
    return [sys.executable if x=="{python}" else x for x in command]

def stage_files(stage, config_rel):
    files=set(stage.get("requires",[]))
    command=stage.get("command",[])
    for token in command:
        if isinstance(token,str) and token.endswith((".py",".yaml",".yml",".json")) and not token.startswith("{"):
            candidate=ROOT/token
            if candidate.exists(): files.add(token)
    files.add(config_rel)
    return sorted(files)

def fingerprint(stage, config_rel):
    return {p:sha256(ROOT/p) for p in stage_files(stage, config_rel)}

def topo(stages, selected_ids):
    byid={s["id"]:s for s in stages}
    ordered=[]; visiting=set(); visited=set()
    def visit(sid):
        if sid in visited:return
        if sid in visiting: raise ValueError(f"Dependency cycle involving {sid}")
        if sid not in byid: raise ValueError(f"Unknown dependency stage {sid}")
        visiting.add(sid)
        for dep in byid[sid].get("depends_on",[]): visit(dep)
        visiting.remove(sid); visited.add(sid)
        if sid in selected_ids: ordered.append(byid[sid])
    for sid in selected_ids: visit(sid)
    return ordered

def latest_manifest(log_dir):
    files=sorted(log_dir.glob("*_manifest.json"),key=lambda p:p.stat().st_mtime,reverse=True)
    for p in files:
        try:return json.loads(p.read_text(encoding="utf-8"))
        except Exception:continue
    return {}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default="config/amipo_pipeline.json",help="Runner-schema pipeline JSON, relative to project root.")
    ap.add_argument("--mode",choices=["dry-run","full","resume","evaluate"],default="dry-run")
    ap.add_argument("--only",action="append")
    ap.add_argument("--force",action="store_true")
    ap.add_argument("--allow-incomplete",action="store_true")
    ap.add_argument("--allow-protector-reruns",action="store_true",
                    help="Explicitly permit enabled protection stages to execute.")
    ap.add_argument("--allow-attacker-training",action="store_true",
                    help="Explicitly permit enabled attacker-training stages to execute.")
    args=ap.parse_args()
    config_rel=str(Path(args.config))
    config_path=(ROOT/config_rel).resolve()
    if ROOT.resolve() not in config_path.parents or not config_path.is_file():
        raise SystemExit(f"Invalid or missing pipeline config: {args.config}")
    cfg=load_config(config_path); stages=cfg["stages"]; byid={s["id"]:s for s in stages}
    if args.only:
        unknown=set(args.only)-set(byid)
        if unknown: raise SystemExit(f"Unknown stage IDs: {sorted(unknown)}")
        selected_ids=set(args.only)
    else:
        selected_ids={s["id"] for s in stages if s.get("enabled",True)
                      and (args.mode!="evaluate" or s.get("group")=="evaluation")}
    if args.mode=="evaluate":
        selected_ids={sid for sid in selected_ids if byid[sid].get("group")=="evaluation"}
    selected=topo(stages,selected_ids)
    run_id=dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir=ROOT/cfg.get("log_dir","results/pipeline_runs"); log_dir.mkdir(parents=True,exist_ok=True)
    log_path=log_dir/f"run_{run_id}.log"; manifest_path=log_dir/f"run_{run_id}_manifest.json"
    prior=latest_manifest(log_dir)
    prior_byid={x.get("id"):x for x in prior.get("stages",[])}
    manifest={"project":cfg.get("project_name","AMIPO"),"run_id":run_id,
              "started_at":dt.datetime.now().astimezone().isoformat(),"mode":args.mode,
              "python":sys.executable,"python_version":sys.version,"cwd":str(ROOT),"stages":[]}
    def log(msg):
        print(msg,flush=True)
        with log_path.open("a",encoding="utf-8") as f:f.write(msg+"\n")
    log(f"AMIPO | mode={args.mode} | run={run_id}")
    failures=0
    for stage in selected:
        sid=stage["id"]; cmd=expand_command(stage.get("command",[]))
        if args.force and "scripts/run_research_protectors.py" in cmd and "--force" not in cmd:
            cmd.append("--force")
        required=stage.get("requires",[]); outputs=stage.get("outputs",[])
        missing=[x for x in required if not (ROOT/x).exists()]
        dep_errors=[]
        for dep in stage.get("depends_on",[]):
            dep_stage=byid[dep]
            # Disabled prerequisites are accepted only when their declared artifacts exist.
            if not dep_stage.get("enabled",True) and not all((ROOT/x).exists() for x in dep_stage.get("outputs",[])):
                dep_errors.append(dep)
            elif dep in {x["id"] for x in manifest["stages"]}:
                prior_dep=next(x for x in manifest["stages"] if x["id"]==dep)
                if prior_dep.get("status") not in ("success","skipped_verified"):
                    dep_errors.append(dep)
            elif dep_stage.get("enabled",True) and dep not in {x["id"] for x in manifest["stages"]}:
                dep_errors.append(dep)
        input_hashes=fingerprint(stage, config_rel)
        output_hashes={x:sha256(ROOT/x) for x in outputs}
        entry={"id":sid,"group":stage.get("group"),"command":cmd,"requires":required,
               "outputs":outputs,"input_sha256":input_hashes,"output_sha256_before":output_hashes}
        if missing or dep_errors:
            entry.update(status="blocked",missing_inputs=missing,unsatisfied_dependencies=dep_errors)
            log(f"[BLOCKED] {sid}: missing={missing}; dependencies={dep_errors}")
            manifest["stages"].append(entry); failures+=1
            if not args.allow_incomplete:break
            continue
        if stage.get("group")=="protection" and not args.allow_protector_reruns:
            entry.update(status="blocked_protector_safeguard")
            log(f"[SAFEGUARD] {sid}: protection stage requires --allow-protector-reruns")
            manifest["stages"].append(entry); failures+=1
            if not args.allow_incomplete:break
            continue
        if stage.get("group")=="attackers" and not args.allow_attacker_training:
            entry.update(status="blocked_attacker_training_safeguard")
            log(f"[SAFEGUARD] {sid}: attacker training requires --allow-attacker-training")
            manifest["stages"].append(entry); failures+=1
            if not args.allow_incomplete:break
            continue
        if not cmd:
            entry.update(status="blocked_no_command"); manifest["stages"].append(entry); failures+=1; continue
        prior_stage=prior_byid.get(sid,{})
        prior_inputs=prior_stage.get("input_sha256",{})
        prior_outputs=prior_stage.get("output_sha256_after",{})
        outputs_exist=bool(outputs) and all((ROOT/x).is_file() for x in outputs)
        verified=(outputs_exist and prior_inputs==input_hashes and
                  prior_outputs=={x:sha256(ROOT/x) for x in outputs})
        if args.mode=="resume" and verified and not args.force:
            entry.update(status="skipped_verified",output_sha256_after=prior_outputs)
            log(f"[SKIP] {sid}: outputs and provenance hashes match prior manifest")
            manifest["stages"].append(entry); continue

        # Never overwrite existing artifacts without explicit approval.
        existing_outputs = [
            x for x in outputs
            if (ROOT / x).exists()
        ]

        if existing_outputs and not args.force:
            entry.update(
                status="blocked_existing_outputs",
                existing_outputs=existing_outputs,
                error="Existing outputs are immutable unless --force is supplied."
            )
            log(
                f"[SAFEGUARD] {sid}: existing outputs detected; "
                f"rerun with --force only after backing them up: {existing_outputs}"
            )
            manifest["stages"].append(entry)
            failures += 1
            if not args.allow_incomplete:
                break
            continue

        if args.mode=="dry-run":
            entry["status"]="planned"; log("[PLAN] "+sid+": "+shlex.join(cmd))
            manifest["stages"].append(entry); continue
        log("[RUN] "+sid+": "+shlex.join(cmd)); started=time.perf_counter()
        try:
            proc=subprocess.run(cmd,cwd=ROOT,check=False)
            entry["return_code"]=proc.returncode
            entry["duration_seconds"]=round(time.perf_counter()-started,3)
            missing_outputs=[x for x in outputs if not (ROOT/x).is_file()]
            if proc.returncode==0 and not missing_outputs:
                entry["status"]="success"
            else:
                entry["status"]="failed"; entry["missing_outputs"]=missing_outputs
                entry["error"]=f"exit={proc.returncode}"
                failures+=1
        except Exception as exc:
            entry.update(status="failed",error=repr(exc)); failures+=1
        entry["output_sha256_after"]={x:sha256(ROOT/x) for x in outputs}
        manifest["stages"].append(entry)
        log(f"[{entry['status'].upper()}] {sid}")
        if failures and not args.allow_incomplete:break
    manifest["finished_at"]=dt.datetime.now().astimezone().isoformat()
    manifest["status"]="dry_run_complete" if args.mode=="dry-run" else ("success" if not failures else "incomplete_or_failed")
    manifest["log_file"]=str(log_path.relative_to(ROOT))
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    log(f"Manifest: {manifest_path.relative_to(ROOT)}")
    log(f"Final status: {manifest['status']}")
    return 0 if not failures else 1

if __name__=="__main__": raise SystemExit(main())
