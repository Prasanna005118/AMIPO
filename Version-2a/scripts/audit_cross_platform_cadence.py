#!/usr/bin/env python3
"""E4: per-identity cross-platform hour/weekday histogram similarity audit."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.distance import jensenshannon
from temporal_common import BASELINE, NEW_ROOT, load_frame, parse_ts, write_json


def profile(frame):
    groups={}
    for row in frame.itertuples(index=False):
        ts=parse_ts(row.timestamps); h=np.bincount(ts.hour,minlength=24).astype(float)+1e-9; w=np.bincount(ts.day_of_week,minlength=7).astype(float)+1e-9
        groups.setdefault(str(row.unified_user_id),{})[str(row.platform)]={'hour':h/h.sum(),'weekday':w/w.sum()}
    vals=[]
    for uid,ps in groups.items():
        names=sorted(ps)
        for i in range(len(names)):
            for j in range(i+1,len(names)):
                a,b=ps[names[i]],ps[names[j]]
                vals.append({'uid':uid,'platform_a':names[i],'platform_b':names[j],
                  'hour_js':float(jensenshannon(a['hour'],b['hour'])),
                  'weekday_js':float(jensenshannon(a['weekday'],b['weekday']))})
    return pd.DataFrame(vals)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--baseline',type=Path,default=BASELINE); p.add_argument('--protected',type=Path,default=NEW_ROOT/'gap_reorder'/'xsitetraj_gap_reorder_features.parquet'); p.add_argument('--output',type=Path,default=Path('results/audit/temporal_research_suite/e4_cross_platform_cadence.csv')); a=p.parse_args()
    b=profile(load_frame(a.baseline)); q=profile(load_frame(a.protected)); m=b.merge(q,on=['uid','platform_a','platform_b'],suffixes=('_baseline','_protected'))
    m.to_csv(a.output,index=False); report={'matched_identity_platform_pairs':len(m),'baseline_hour_js_mean':float(m.hour_js_baseline.mean()),'protected_hour_js_mean':float(m.hour_js_protected.mean()),'baseline_weekday_js_mean':float(m.weekday_js_baseline.mean()),'protected_weekday_js_mean':float(m.weekday_js_protected.mean()),'output':str(a.output)}; write_json(report,a.output.with_suffix('.json')); print(report)
if __name__=='__main__':main()
