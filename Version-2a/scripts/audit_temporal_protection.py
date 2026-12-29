#!/usr/bin/env python3
"""E0 audit: timestamps, derived features, identity split overlap and pair shortcuts."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from temporal_common import BASELINE, load_frame, parse_ts, gaps_seconds, pair_index, write_json


def feature_rebuild_audit(frame, sample_n=500, seed=42):
    rng=np.random.default_rng(seed); picks=np.sort(rng.choice(len(frame),min(sample_n,len(frame)),replace=False))
    maxerr=np.zeros(8); checked=0; bad=[]; unit=[]
    for i in picks:
        row=frame.iloc[int(i)]; ts=parse_ts(row.timestamps)
        stored=np.stack([np.asarray(x,dtype=np.float32) for x in row.features])
        rebuilt=stored.copy(); h=ts.hour.to_numpy(); wd=ts.day_of_week.to_numpy(); gaps=gaps_seconds(ts)
        rebuilt[:,2]=np.sin(2*np.pi*h/24); rebuilt[:,3]=np.cos(2*np.pi*h/24)
        rebuilt[:,4]=np.sin(2*np.pi*wd/7); rebuilt[:,5]=np.cos(2*np.pi*wd/7)
        rebuilt[:,6]=np.log1p(gaps)
        # Existing spatial and log-distance columns are not derivable here; compare only rebuilt temporal columns.
        errs=np.max(np.abs(stored[:,2:7]-rebuilt[:,2:7]),axis=0)
        maxerr[2:7]=np.maximum(maxerr[2:7],errs); checked+=1
        if np.max(errs)>2e-4: bad.append({"row":int(i),"max_temporal_feature_error":float(np.max(errs))})
        if len(gaps)>1: unit.extend(gaps[1: min(len(gaps),20)].tolist())
    return {"sampled_rows":checked,"max_abs_error_by_feature_index":{str(i):float(maxerr[i]) for i in range(8)},
            "mismatched_rows":bad[:100],"mismatch_count":len(bad),
            "sample_gap_seconds_quantiles":np.quantile(unit,[0,.5,.9,.99,1]).tolist() if unit else []}


def overlap_audit(frame):
    by={s:set(frame.loc[frame.split==s,"unified_user_id"].astype(str)) for s in ["train","validation","test"]}
    return {"unique_identities_by_split":{k:len(v) for k,v in by.items()},
      "train_validation_overlap":len(by["train"]&by["validation"]),
      "train_test_overlap":len(by["train"]&by["test"]),
      "validation_test_overlap":len(by["validation"]&by["test"]),
      "interpretation":"Any overlap means the current split protocol is not open-set by identity."}


def trivial_pair_auc(frame, seed=42):
    pairs=pair_index(frame,seed)["test"]
    X=[]; y=[]
    for a,b,label in pairs:
        ra,rb=frame.iloc[a],frame.iloc[b]
        fa=np.stack(ra.features).astype(float); fb=np.stack(rb.features).astype(float)
        ca=fa[:,:2].mean(axis=0); cb=fb[:,:2].mean(axis=0)
        da=(parse_ts(ra.timestamps)[-1]-parse_ts(ra.timestamps)[0]).total_seconds()
        db=(parse_ts(rb.timestamps)[-1]-parse_ts(rb.timestamps)[0]).total_seconds()
        fa = np.stack(ra.features).astype(np.float64)
        ha = np.histogram(fa[:, 2], bins=8, range=(-1, 1))[0] + 1
        fb = np.stack(rb.features).astype(np.float64)
        hb = np.histogram(fb[:, 2], bins=8, range=(-1, 1))[0] + 1
        # Similarity-oriented scalar features; AUC can be flipped, so report max(AUC,1-AUC).
        X.append([abs(int(ra.sequence_length)-int(rb.sequence_length)),abs(np.log1p(da)-np.log1p(db)),
                  float(np.linalg.norm(ca-cb)),float(np.mean(np.abs(ha/ha.sum()-hb/hb.sum())))])
        y.append(label)
    names=["abs_length_difference","abs_log_duration_difference","centroid_distance","hour_histogram_l1"]
    out={}
    for j,n in enumerate(names):
        # Convert distance to negative similarity score.
        auc=roc_auc_score(y,-np.asarray(X)[:,j]); out[n]={"auc_distance_score":float(auc),"orientation_free_auc":float(max(auc,1-auc))}
    return out


def main():
    p=argparse.ArgumentParser(); p.add_argument("--baseline",type=Path,default=BASELINE); p.add_argument("--output",type=Path,default=Path("results/audit/temporal_research_suite")); p.add_argument("--sample",type=int,default=500); a=p.parse_args()
    f=load_frame(a.baseline); report={"path":str(a.baseline),"rows":len(f),"columns":list(f.columns),
      "split_counts":f.split.value_counts().to_dict(),"platform_counts":f.platform.value_counts().to_dict(),
      "feature_rebuild":feature_rebuild_audit(f,a.sample),"identity_overlap":overlap_audit(f),
      "trivial_pair_auc":trivial_pair_auc(f)}
    a.output.mkdir(parents=True,exist_ok=True); write_json(report,a.output/"e0_audit.json")
    print(pd.Series({"rows":len(f),**report["identity_overlap"]}).to_string()); print("Feature rebuild:",report["feature_rebuild"]); print("Trivial pair AUC:",report["trivial_pair_auc"]); print("Saved",a.output/"e0_audit.json")
if __name__=="__main__": main()
