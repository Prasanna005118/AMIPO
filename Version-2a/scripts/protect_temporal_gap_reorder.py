#!/usr/bin/env python3
"""Design B: permute within-sequence positive gaps, preserving gap multiset and total duration."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from temporal_common import BASELINE, NEW_ROOT, load_frame, parse_ts, rebuild_features, save_protected, write_json


def reorder_gaps(ts, rng):
    gaps=np.diff(ts.asi8).astype(np.int64)
    if len(gaps)>1:
        perm=gaps.copy(); rng.shuffle(perm); gaps=perm
    ns=np.empty(len(ts),dtype=np.int64); ns[0]=ts.asi8[0]
    if len(ns)>1: ns[1:]=ns[0]+np.cumsum(gaps,dtype=np.int64)
    return pd.to_datetime(ns,utc=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument("--baseline",type=Path,default=BASELINE); p.add_argument("--output",type=Path,default=NEW_ROOT/"gap_reorder"/"xsitetraj_gap_reorder_features.parquet"); p.add_argument("--seed",type=int,default=42); a=p.parse_args()
    f=load_frame(a.baseline); out=f.copy(deep=True); rng=np.random.default_rng(a.seed); changed=0; duration_ratios=[]; max_order=0
    for i,row in f.iterrows():
        ts=parse_ts(row.timestamps); pt=reorder_gaps(ts,rng); max_order=max(max_order,int(np.max(np.maximum(-np.diff(pt.asi8),0))) if len(pt)>1 else 0); changed+=int(not np.array_equal(ts.asi8,pt.asi8))
        out.at[i,"timestamps"]=list(pt.to_pydatetime()); out.at[i,"features"]=rebuild_features(row.features,pt).tolist()
        od=(ts[-1]-ts[0]).total_seconds(); nd=(pt[-1]-pt[0]).total_seconds(); duration_ratios.append(nd/od if od>0 else 1.)
    save_protected(out,a.output); report={"method":"within_sequence_gap_permutation","seed":a.seed,"sequences":len(f),"changed_sequences":changed,"ordering_violations":max_order,"duration_ratio_quantiles":np.quantile(duration_ratios,[0,.01,.05,.5,.95,.99,1]).tolist(),"output":str(a.output),"preserves_gap_multiset_and_total_duration":True}
    write_json(report,a.output.with_name("report.json")); print(report)
if __name__=="__main__":main()
