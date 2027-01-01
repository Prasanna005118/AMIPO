#!/usr/bin/env python3
"""Evidence-driven Phase 8 report builder; never trains or reruns protectors."""
from __future__ import annotations
import argparse, csv, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT=Path(__file__).resolve().parents[1]
PHASE8=ROOT/"results/evaluation/phase8"
OUT=PHASE8/"final"

def read_json(path:Path):
    try:return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError):return None

def read_csv(path:Path):
    if not path.is_file():return []
    with path.open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))

def digest(path:Path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def load_evidence(ili_root: Path):
    sources={
      "adaptive_suite":PHASE8/"attackers/phase8_adaptive_attacker_suite.json",
      "metadata_summary":PHASE8/"metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv",
      "utility_summary":PHASE8/"phase8_utility_summary.csv",
      "diagnostics":PHASE8/"phase8_report.json",
      "ili_scenarios":ili_root/"ili_scenario_comparison.csv",
    }
    data={}
    for key,path in sources.items():
        data[key]=read_json(path) if path.suffix==".json" else read_csv(path)
    provenance={k:{"path":str(p.relative_to(ROOT)),"exists":p.exists(),
                   "sha256":digest(p) if p.is_file() else None} for k,p in sources.items()}
    return data,provenance

def fmt(x):
    try:return f"{float(x):.4f}"
    except (TypeError,ValueError):return "not available"

def build_report(data,provenance):
    suite=data["adaptive_suite"] or {}
    results=suite.get("results",{}) if isinstance(suite,dict) else {}
    report={
      "generated_at_utc":datetime.now(timezone.utc).isoformat(),
      "status":"evidence_inventory",
      "protector_rerun":False,
      "attacker_training":False,
      "adaptive_suite_seed":suite.get("seed") if isinstance(suite,dict) else None,
      "adaptive_results":results,
      "metadata_fa_ldp_five_seed_summary":data["metadata_summary"],
      "utility_diagnostics":data["utility_summary"],
      "phase8_diagnostics":data["diagnostics"],
      "ili_scenarios":data["ili_scenarios"],
      "source_provenance":provenance,
      "limitations":[
        "Only values present in the current project artifacts are reported; no historical metric constants are embedded in this script.",
        "Frozen and adaptive attacker protocols are distinct and are not pooled.",
        "The metadata five-seed sweep is kept separate from any single-run metadata evaluation.",
        "Temporal perturbation utility is not a privacy result unless a compatible temporal attacker artifact is present.",
        "LINKSOCIAL ranking results are conditional on the candidate construction recorded by the attacker artifact; do not call them open-world retrieval.",
        "A numerical ILI is not interpreted as complete or protocol-homogeneous unless its source report explicitly establishes that coverage.",
        "Utility measurements have different units and are not averaged into a global utility score."
      ]
    }
    return report

def markdown(report):
    lines=["# AMIPO Phase 8 — Evidence-driven consolidated report","",
           f"- Generated: {report['generated_at_utc']}",
           "- Protectors rerun: no","- Attacker training performed: no","",
           "## Adaptive attacker evidence","",
           "| Experiment | Status | Evidence summary |","|---|---|---|"]
    for name,result in report["adaptive_results"].items():
        status=result.get("status","unknown") if isinstance(result,dict) else "unknown"
        summary=[]
        if isinstance(result,dict):
            for arm in ("original","protected"):
                metrics=result.get(arm,{})
                test=metrics.get("test",{}) if isinstance(metrics,dict) else {}
                if test:
                    summary.append(arm+": F1="+fmt(test.get("f1",test.get("macro_f1")))+
                                   ", ROC-AUC="+fmt(test.get("roc_auc")))
                ranking=metrics.get("test_ranking") if isinstance(metrics,dict) else None
                if ranking:summary.append(arm+" MAP="+fmt(ranking.get("map")))
        lines.append(f"| {name} | {status} | {'; '.join(summary) or 'See raw JSON'} |")
    lines += ["","## Metadata FA-LDP five-seed summary","","| Epsilon | Baseline leakage mean | Protected leakage mean | Delta mean | Seeds |",
              "|---:|---:|---:|---:|---:|"]
    for row in report["metadata_fa_ldp_five_seed_summary"]:
        lines.append("| "+ " | ".join([str(row.get("epsilon","")),fmt(row.get("baseline_leakage_mean")),
                    fmt(row.get("protected_leakage_mean")),fmt(row.get("delta_mean")),str(row.get("n_seeds",""))])+" |")
    lines += ["","## Utility diagnostics","","Utility metrics remain modality-specific. See `phase8_utility_summary.csv` and the source diagnostics JSON.",
              "","## Source provenance",""]
    for name,item in report["source_provenance"].items():
        lines.append(f"- `{name}`: {'present' if item['exists'] else 'missing'}; SHA-256 `{item['sha256'] or 'not available'}`")
    lines += ["","## Limitations",""]+[f"- {x}" for x in report["limitations"]]
    return "\n".join(lines)+"\n"

def main():
    global ROOT, PHASE8, OUT, ILI_ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--ili-root", default="results/evaluation/phase8/ili_full_custom_min")
    args=parser.parse_args()
    ROOT=args.project_root.resolve()
    PHASE8=ROOT/"results/evaluation/phase8"
    OUT=PHASE8/"final"
    ILI_ROOT=ROOT/args.ili_root
    OUT.mkdir(parents=True,exist_ok=True)
    data,provenance=load_evidence(ILI_ROOT)
    report=build_report(data,provenance)
    (OUT/"phase8_final_report.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    (OUT/"PHASE8_FINAL_REPORT.md").write_text(markdown(report),encoding="utf-8")
    print(f"Evidence-driven Phase 8 report written to {OUT}")
    print("No protector was rerun and no attacker was trained.")

if __name__=="__main__":main()
