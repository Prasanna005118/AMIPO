"""Matched baseline/frozen/adaptive LINKSOCIAL stylometric evaluation."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,f1_score,
 precision_score,recall_score,roc_auc_score,average_precision_score,confusion_matrix)
from attackers.stylometric.linksocial_attacker import LinkSocialStylometricAttacker, PAIR_COLS

def choose_threshold(y,s):
    best=(-1,0.)
    for t in np.unique(np.r_[s,0.]):
        f=f1_score(y,s>=t,zero_division=0)
        if f>best[0]: best=(f,float(t))
    return best[1]

def score_metrics(y,s,t):
    pred=(s>=t).astype(int)
    out={"n":int(len(y)),"threshold":float(t),
      "accuracy":float(accuracy_score(y,pred)),
      "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
      "precision":float(precision_score(y,pred,zero_division=0)),
      "recall":float(recall_score(y,pred,zero_division=0)),
      "f1":float(f1_score(y,pred,zero_division=0)),
      "confusion_matrix_tn_fp_fn_tp":confusion_matrix(y,pred,labels=[0,1]).ravel().tolist()}
    if len(np.unique(y))==2:
        out["roc_auc"]=float(roc_auc_score(y,s))
        out["pr_auc_average_precision"]=float(average_precision_score(y,s))
    return out

def save_preds(path,pairs,s,t):
    d=pairs[PAIR_COLS].copy()
    d["score"]=s; d["prediction"]=(s>=t).astype(int)
    path.parent.mkdir(parents=True,exist_ok=True); d.to_parquet(path,index=False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--original-profiles",default="data/cross_platform/linksocial/profiles.parquet")
    ap.add_argument("--protected-profiles",required=True)
    ap.add_argument("--pairs",default="data/cross_platform/linksocial/identity_pairs.parquet")
    ap.add_argument("--output-dir",default="results/evaluation/stylometric_linksocial")
    ap.add_argument("--seed",type=int,default=42); ap.add_argument("--c",type=float,default=1.)
    args=ap.parse_args(); root=Path(args.root).resolve()
    def path(x):
        p=Path(x); return p if p.is_absolute() else root/p
    orig_path,prot_path,pairs_path=map(path,[args.original_profiles,args.protected_profiles,args.pairs])
    out=path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    pairs=pd.read_parquet(pairs_path)
    # Verify fixed manifest; do not regenerate pairs for protected profiles.
    original=LinkSocialStylometricAttacker(root,orig_path,pairs_path,args.seed,args.c)
    op,oq=original.load()
    protected=LinkSocialStylometricAttacker(root,prot_path,pairs_path,args.seed,args.c)
    pp,pq=protected.load()
    for col in PAIR_COLS:
        if not oq[col].reset_index(drop=True).equals(pq[col].reset_index(drop=True)):
            raise ValueError(f"Pair manifest mismatch: {col}")
    if not op.profile_file.reset_index(drop=True).equals(pp.profile_file.reset_index(drop=True)):
        raise ValueError("Original/protected profile populations or order differ")

    def fit_and_eval(attacker,profiles,prefix):
        attacker.fit(profiles,oq)
        val=oq[oq.split=="validation"].reset_index(drop=True)
        test=oq[oq.split=="test"].reset_index(drop=True)
        sv=attacker.score(profiles,val); st=attacker.score(profiles,test)
        threshold=choose_threshold(val.label.to_numpy(),sv); attacker.threshold=threshold
        attacker.save(out/prefix/"model.joblib")
        save_preds(out/prefix/"validation_predictions.parquet",val,sv,threshold)
        save_preds(out/prefix/"test_predictions.parquet",test,st,threshold)
        return {"validation":score_metrics(val.label.to_numpy(),sv,threshold),
                "test":score_metrics(test.label.to_numpy(),st,threshold),
                "threshold_selected_on":"validation"}

    baseline=fit_and_eval(original,op,"baseline")
    # Frozen protocol: baseline vectorizers, scaler and classifier; baseline threshold.
    frozen={}
    for split in ("validation","test"):
        q=oq[oq.split==split].reset_index(drop=True)
        s=original.score(pp,q); t=baseline["validation"]["threshold"]
        frozen[split]=score_metrics(q.label.to_numpy(),s,t)
        save_preds(out/"frozen"/f"{split}_predictions.parquet",q,s,t)
    adaptive=fit_and_eval(protected,pp,"adaptive")

    report={"dataset":"LINKSOCIAL","task":"biography-only cross-platform same-identity verification",
      "text_field":"bio","excluded_fields":["username","full_name","external_url","location",
      "picture_url","bigrams","all precomputed 38 cross-platform features"],
      "protocols":{"baseline":{"train":"original train bios","metrics":baseline},
       "frozen":{"model":"original-trained attacker","threshold":"original validation",
                 "metrics":frozen},
       "adaptive":{"train":"protected train bios","metrics":adaptive}},
      "alignment":{"pair_count":len(oq),"pairs_by_split":oq.split.value_counts().to_dict(),
       "labels":oq.label.value_counts().to_dict(),"exact_pair_manifest_verified":True,
       "profile_population_and_order_verified":True},
      "attacker":{"model":"StandardScaler + LinearSVC",
       "features":"character/word TF-IDF cosine plus paired stylometric surface statistics",
       "seed":args.seed,"C":args.c}}
    (out/"stylometric_linksocial_report.json").write_text(json.dumps(report,indent=2,default=str))
    print(json.dumps(report,indent=2,default=str))

if __name__=="__main__": main()
