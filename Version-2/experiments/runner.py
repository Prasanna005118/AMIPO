from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description="Run reproducible AMIPO Phase-4 sensitivity experiments.")
    p.add_argument("--alphas",default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    p.add_argument("--aggregation",choices=["min","mean","max"],default="min")
    p.add_argument("--manifest",default="experiments/configs/attacker_evaluation.json")
    p.add_argument("--bootstrap",type=int,default=500)
    a=p.parse_args()
    cmd=[sys.executable,"-m","evaluation.attacker_evaluator",
         "--manifest",a.manifest,"--alphas",a.alphas,
         "--dataset-aggregation",a.aggregation]
    subprocess.run(cmd,cwd=ROOT,check=True)
    # Preserve a compact run record so alpha/aggregation choices are traceable.
    out=ROOT/"results/evaluation/experiments"; out.mkdir(parents=True,exist_ok=True)
    record={"alphas":[float(x) for x in a.alphas.split(",")],
            "dataset_aggregation":a.aggregation,"manifest":a.manifest,
            "bootstrap_replicates":a.bootstrap}
    (out/"latest_phase4_experiment.json").write_text(json.dumps(record,indent=2))
if __name__=="__main__": main()
