#!/usr/bin/env python3
"""E2 diagnostic arms: shuffle gap order or hour/weekday event features."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from temporal_common import BASELINE, NEW_ROOT, load_frame, parse_ts, rebuild_features, save_protected, write_json


def main():
    p=argparse.ArgumentParser(); p.add_argument('--baseline',type=Path,default=BASELINE); p.add_argument('--output-dir',type=Path,default=NEW_ROOT/'diagnostics'); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    f=load_frame(a.baseline); rng=np.random.default_rng(a.seed); gap=f.copy(deep=True); phase=f.copy(deep=True)
    for i,row in f.iterrows():
        ts=parse_ts(row.timestamps); arr=np.stack([np.asarray(z,dtype=np.float32) for z in row.features]).copy()
        gaps=np.diff(ts.asi8).astype(np.int64); shuffled=gaps.copy(); rng.shuffle(shuffled); ns=np.empty(len(ts),dtype=np.int64); ns[0]=ts.asi8[0]
        if len(ts)>1: ns[1:]=ns[0]+np.cumsum(shuffled)
        pts=pd.to_datetime(ns,utc=True); gap.at[i,'timestamps']=list(pts.to_pydatetime()); gap.at[i,'features']=rebuild_features(row.features,pts).tolist()
        if len(arr)>1:
            order=rng.permutation(len(arr)); arr[:,2:6]=arr[order,2:6]
        phase.at[i,'features']=arr.tolist()
    p1=a.output_dir/'gap_order_shuffle.parquet'; p2=a.output_dir/'hour_weekday_shuffle_diagnostic.parquet'; save_protected(gap,p1); save_protected(phase,p2)
    write_json({'seed':a.seed,'gap_order_shuffle':str(p1),'hour_weekday_shuffle':str(p2),'warning':'hour_weekday_shuffle_diagnostic intentionally changes feature channels without changing timestamps; diagnostic-only, not a coherent timestamp protector.'},a.output_dir/'report.json'); print('Saved',p1,p2)
if __name__=='__main__':main()
