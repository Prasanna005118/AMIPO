from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, roc_auc_score, average_precision_score
from evaluation.ili import normalized_leakage, aggregate_family_scores, calculate_ili, alpha_sweep

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "experiments" / "configs" / "attacker_evaluation.json"

def classification_metrics(path, label_col="y_true", pred_col="y_pred"):
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    if not {label_col, pred_col}.issubset(df.columns):
        raise ValueError(f"{path}: missing {label_col}/{pred_col}")
    d = df[[label_col,pred_col]].dropna()
    y, pred = d[label_col].astype(int).to_numpy(), d[pred_col].astype(int).to_numpy()
    if len(y)==0: raise ValueError("Empty classification artifact")
    classes, counts = np.unique(y, return_counts=True)
    majority = classes[np.argmax(counts)]
    prior = np.full(len(y), majority)
    score = float(f1_score(y,pred,average="macro",zero_division=0))
    baseline = float(f1_score(y,prior,average="macro",zero_division=0))
    return {"score":score,"baseline":baseline,"metric":"macro_f1","n":len(y),
            "accuracy":float(accuracy_score(y,pred)),
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "class_distribution":{str(k):int(v) for k,v in zip(classes,counts)}}

def expected_random_ap(n,p):
    if n<=0 or p<=0: return np.nan
    if p>=n or n==1: return 1.0
    total=0.0
    for k in range(1,n+1):
        total += (p/n)*(1+(k-1)*(p-1)/(n-1))/k
    return total/p

def ranking_metrics(path, query_cols, label_col="label", score_col="score"):
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    needed=set(query_cols+[label_col,score_col])
    if not needed.issubset(df.columns):
        raise ValueError(f"{path}: missing columns {sorted(needed-set(df.columns))}")
    df[label_col]=pd.to_numeric(df[label_col],errors="coerce")
    df[score_col]=pd.to_numeric(df[score_col],errors="coerce")
    df=df.dropna(subset=query_cols+[label_col,score_col])
    query_rows=[]
    for key,g in df.groupby(query_cols,dropna=False,sort=False):
        g=g.sort_values(score_col,ascending=False)
        rel=g[label_col].astype(int).to_numpy()
        n=len(rel); p=int(rel.sum())
        if p==0: continue
        prec=np.cumsum(rel)/np.arange(1,n+1)
        ap=float((prec*rel).sum()/p)
        first=int(np.flatnonzero(rel)[0])
        query_rows.append({"query":str(key),"n":n,"positives":p,"ap":ap,
                           "random_ap":expected_random_ap(n,p),
                           "reciprocal_rank":1/(first+1),"p_at_1":float(rel[0])})
    total=int(df.groupby(query_cols,dropna=False).ngroups)
    eligible=len(query_rows)
    if not query_rows: raise ValueError("No queries contain a positive candidate")
    q=pd.DataFrame(query_rows)
    return {"score":float(q.ap.mean()),"baseline":float(q.random_ap.mean()),
            "metric":"map","total_queries":total,"eligible_queries":eligible,
            "no_positive_queries":total-eligible,
            "coverage":eligible/total if total else 0.0,
            "mrr":float(q.reciprocal_rank.mean()),"p_at_1":float(q.p_at_1.mean()),
            "mean_candidates":float(df.groupby(query_cols).size().mean())}

def bootstrap_metric_ci(path, task, item, n_boot=500, seed=42):
    # Percentile CI: rows for classification, eligible query clusters for ranking.
    rng=np.random.default_rng(seed)
    df=pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    values=[]
    if task=="classification":
        cols=[item.get("label_col","y_true"),item.get("pred_col","y_pred")]
        d=df[cols].dropna()
        y=d.iloc[:,0].astype(int).to_numpy(); pred=d.iloc[:,1].astype(int).to_numpy()
        if len(y)<2: return None
        for _ in range(n_boot):
            ix=rng.integers(0,len(y),len(y))
            a,b=y[ix],pred[ix]
            classes,counts=np.unique(a,return_counts=True)
            maj=classes[np.argmax(counts)]
            base=f1_score(a,np.full(len(a),maj),average="macro",zero_division=0)
            score=f1_score(a,b,average="macro",zero_division=0)
            if base<1: values.append(max(0,(score-base)/(1-base)))
    else:
        qcols=item["query_cols"]; label=item.get("label_col","label"); scorecol=item.get("score_col","score")
        d=df.dropna(subset=qcols+[label,scorecol])
        groups=[g for _,g in d.groupby(qcols,dropna=False)]
        eligible=[g for g in groups if int(pd.to_numeric(g[label]).sum())>0]
        if len(eligible)<2: return None
        for _ in range(n_boot):
            sampled=[eligible[i] for i in rng.integers(0,len(eligible),len(eligible))]
            aps=[]; bases=[]
            for g in sampled:
                g=g.sort_values(scorecol,ascending=False)
                rel=pd.to_numeric(g[label]).astype(int).to_numpy()
                n=len(rel); positives=int(rel.sum())
                prec=np.cumsum(rel)/np.arange(1,n+1)
                aps.append(float((prec*rel).sum()/positives))
                bases.append(expected_random_ap(n,positives))
            score=float(np.mean(aps)); base=float(np.mean(bases))
            if base<1: values.append(max(0,(score-base)/(1-base)))
    if not values: return None
    return {"lower_95":float(np.quantile(values,.025)),
            "upper_95":float(np.quantile(values,.975)),
            "bootstrap_replicates":len(values),
            "unit":"rows" if task=="classification" else "eligible_queries"}


def main():
    ap=argparse.ArgumentParser(description="Central AMIPO attacker evaluation and ILI")
    ap.add_argument("--manifest",default=str(DEFAULT_MANIFEST))
    ap.add_argument("--alphas",default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    ap.add_argument("--dataset-aggregation",choices=["min","mean","max"],default=None)
    args=ap.parse_args()
    manifest_path=Path(args.manifest)
    if not manifest_path.is_absolute(): manifest_path=ROOT/manifest_path
    cfg=json.loads(manifest_path.read_text())
    aggregation=args.dataset_aggregation or cfg.get("dataset_aggregation","min")
    records=[]
    for item in cfg.get("artifacts",[]):
        path=Path(item["path"])
        if not path.is_absolute(): path=ROOT/path
        if not path.exists():
            records.append({**item,"status":"missing","path":str(path)})
            continue
        try:
            if item["task"]=="classification":
                metrics=classification_metrics(path,item.get("label_col","y_true"),item.get("pred_col","y_pred"))
            elif item["task"]=="ranking":
                metrics=ranking_metrics(path,item["query_cols"],item.get("label_col","label"),item.get("score_col","score"))
            else: raise ValueError(f"Unknown task {item['task']}")
            metrics["normalized_leakage"]=normalized_leakage(metrics["score"],metrics["baseline"])
            metrics["normalized_leakage_ci"]=bootstrap_metric_ci(
                path,item["task"],item,n_boot=int(cfg.get("bootstrap_replicates",500)),
                seed=int(cfg.get("seed",42)))
            records.append({**item,**metrics,"path":str(path),"status":"evaluated"})
        except Exception as exc:
            records.append({**item,"path":str(path),"status":"invalid","error":repr(exc)})
    valid=[r for r in records if r.get("status")=="evaluated"]
    # Require an explicit primary flag to prevent accidental inclusion of
    # diagnostic/alternative models or multiple models from one family.
    primary=[r for r in valid if r.get("primary",False)]
    family_scores=aggregate_family_scores(
        [type("Score",(),{"family":r["family"],"normalized_leakage":r["normalized_leakage"]}) for r in primary],
        dataset_aggregation=aggregation
    ) if primary else {}
    alphas=[float(x) for x in args.alphas.split(",")]
    specialized=cfg.get("specialized_families",["stylometric","metadata","temporal","behavioural","cross_platform"])
    weights=cfg.get("family_weights",{})
    warnings=[]
    if any(r.get("provisional") for r in primary):
        warnings.append("One or more primary family choices are explicitly provisional.")
    if any(r.get("coverage",1.0)<1 for r in primary):
        warnings.append("At least one ranking attacker has incomplete query coverage; MAP is conditional on eligible queries. Coverage must be reported alongside ILI.")
    if aggregation=="min":
        warnings.append("Minimum aggregation across datasets is a conservative sensitivity choice, not a validated universal estimator. Compare min/mean/max.")
    output={"manifest":str(manifest_path),"dataset_aggregation":aggregation,"warnings":warnings,
            "selection_note":"Only manifest entries marked primary=true contribute to ILI. Selection must be validation-only; this evaluator should consume final test artifacts for reporting.",
            "artifacts":records,"family_scores":family_scores,"alpha_sweep":[]}
    if family_scores:
        output["alpha_sweep"]=alpha_sweep(family_scores,alphas,specialized_families=specialized,family_weights=weights)
    out=ROOT/"results"/"evaluation"/"phase4"
    out.mkdir(parents=True,exist_ok=True)
    (out/"attacker_evaluation.json").write_text(json.dumps(output,indent=2,default=str))
    pd.DataFrame(records).to_csv(out/"attacker_evaluation.csv",index=False)
    if output["alpha_sweep"]:
        pd.DataFrame(output["alpha_sweep"]).to_csv(out/"ili_alpha_sensitivity.csv",index=False)
    print(json.dumps({"evaluated":len(valid),"missing":sum(r["status"]=="missing" for r in records),
                      "invalid":sum(r["status"]=="invalid" for r in records),
                      "family_scores":family_scores,"alpha_sweep":output["alpha_sweep"]},indent=2))
    if not family_scores: raise SystemExit("No primary test artifacts configured. Edit the manifest; no ILI was fabricated.")

if __name__=="__main__": main()
