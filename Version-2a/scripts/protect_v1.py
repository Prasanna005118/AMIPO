#!/usr/bin/env python3
"""Run a Version-1 AMIPO protector on a CSV using a JSON configuration."""
import argparse, json
from pathlib import Path
import pandas as pd
from protectors.v1 import (OfflineTextProtector, MetadataProtector, TemporalProtector,
                           BehavioralProtector, CrossPlatformProtector)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True)
    p.add_argument('--config',required=True,help='JSON config'); a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text()); frame=pd.read_csv(a.input); kind=cfg['protector']; seed=cfg.get('seed',42)
    if kind=='text':
        col=cfg['text_column']; prot=OfflineTextProtector(cfg.get('synonym_map',{})); frame[col]=frame[col].fillna('').map(prot.transform)
    elif kind=='metadata': frame=MetadataProtector(seed).transform(frame,cfg['actions'])
    elif kind=='temporal': frame=TemporalProtector(seed).transform(frame,cfg['timestamp_columns'],cfg.get('mode','round'),cfg.get('frequency','1h'),cfg.get('jitter_seconds',0))
    elif kind=='behavioral': frame=BehavioralProtector(seed).transform(frame,cfg['feature_columns'],cfg.get('mode','coarsen'),cfg.get('bins',5),cfg.get('noise_scale',.05),cfg.get('drop_fraction',.1))
    elif kind=='cross_platform': frame=CrossPlatformProtector(seed).transform(frame,cfg['feature_columns'],cfg.get('mode','quantize'),cfg.get('strength',.1),cfg.get('bins',8))
    else: raise SystemExit(f'Unsupported Version-1 protector: {kind}')
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); frame.to_csv(a.output,index=False)
    print(json.dumps({'protector':kind,'input_rows':len(pd.read_csv(a.input)),'output':a.output,'columns':list(frame.columns)},indent=2))
if __name__=='__main__': main()
