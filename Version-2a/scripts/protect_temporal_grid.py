#!/usr/bin/env python3
"""Design A: quantize timestamps to a coarse grid and rebuild all temporal features."""
import argparse
from pathlib import Path
import numpy as np
from temporal_common import BASELINE, NEW_ROOT, load_frame, parse_ts, rebuild_features, save_protected, write_json


def quantize_monotone(ts, grid_hours):
    step=int(grid_hours*3600*1e9)
    if step<=0: raise ValueError("grid-hours must be positive")
    ns=ts.asi8.copy(); q=((ns + step//2)//step)*step
    # Preserve event order even when multiple events quantize to the same grid point.
    for i in range(1,len(q)):
        if q[i] <= q[i-1]: q[i]=q[i-1]+1_000_000_000
    return __import__('pandas').to_datetime(q,utc=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument("--baseline",type=Path,default=BASELINE); p.add_argument("--output",type=Path,default=NEW_ROOT/"grid_6h"/"xsitetraj_grid_features.parquet"); p.add_argument("--grid-hours",type=float,default=6.0); a=p.parse_args()
    f=load_frame(a.baseline); out=f.copy(deep=True); durations=[]; violations=0; changed=0
    for i,row in f.iterrows():
        ts=parse_ts(row.timestamps); pt=quantize_monotone(ts,a.grid_hours); violations+=int(np.sum(np.diff(pt.asi8)<0)); changed+=int(not np.array_equal(ts.asi8,pt.asi8))
        out.at[i,"timestamps"]=list(pt.to_pydatetime()); out.at[i,"features"]=rebuild_features(row.features,pt).tolist()
        d=(ts[-1]-ts[0]).total_seconds(); pdur=(pt[-1]-pt[0]).total_seconds(); durations.append(pdur/d if d>0 else 1.)
    save_protected(out,a.output); report={"method":"timestamp_grid_quantization","grid_hours":a.grid_hours,"sequences":len(f),"changed_sequences":changed,"ordering_violations":violations,"duration_ratio_quantiles":np.quantile(durations,[0,.01,.05,.5,.95,.99,1]).tolist(),"output":str(a.output),"warning":"Coarse quantization may produce substantial duration and cadence distortion; inspect utility before privacy claims."}
    write_json(report,a.output.with_name("report.json")); print(report)
if __name__=="__main__":main()
