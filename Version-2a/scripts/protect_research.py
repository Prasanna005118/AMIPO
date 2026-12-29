#!/usr/bin/env python3
"""Run selected research-backed mechanisms on CSV inputs."""
import argparse,json
from pathlib import Path
import pandas as pd
from protectors.research import CategoricalRandomizedResponse,GeoIndistinguishableProtector,CorrelatedTemporalNoise

def main():
 p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--config',required=True); a=p.parse_args()
 cfg=json.loads(Path(a.config).read_text()); df=pd.read_csv(a.input); kind=cfg['mechanism']
 if kind=='categorical_rr': out=CategoricalRandomizedResponse(cfg['epsilon'],cfg['domains'],cfg.get('seed',42)).transform(df)
 elif kind=='geo_ind': out=GeoIndistinguishableProtector(cfg['epsilon_per_metre'],cfg.get('seed',42)).transform(df,cfg['x_column'],cfg['y_column'])
 elif kind=='temporal_correlated': out=CorrelatedTemporalNoise(cfg.get('sigma',1),cfg.get('rho',.8),cfg.get('seed',42)).transform(df,cfg['sequence_column'],cfg['time_column'],cfg['value_columns'])
 else: raise SystemExit(f'Unknown mechanism: {kind}')
 Path(a.output).parent.mkdir(parents=True,exist_ok=True); out.to_csv(a.output,index=False)
 print(json.dumps({'mechanism':kind,'rows':len(out),'output':a.output},indent=2))
if __name__=='__main__': main()
