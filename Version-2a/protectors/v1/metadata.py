from __future__ import annotations
import pandas as pd
import numpy as np

class MetadataProtector:
    name="v1_metadata"
    def __init__(self, seed=42): self.seed=int(seed)
    def transform(self, frame: pd.DataFrame, actions: dict) -> pd.DataFrame:
        """actions: {column: {op: remove|mask|generalize|coarsen|noise, ...}}"""
        out=frame.copy(); rng=np.random.default_rng(self.seed)
        for col,cfg in actions.items():
            if col not in out: continue
            op=cfg.get('op')
            if op=='remove': out=out.drop(columns=[col])
            elif op=='mask': out[col]=cfg.get('value','[REDACTED]')
            elif op=='generalize':
                mapping=cfg.get('mapping',{}); out[col]=out[col].map(lambda x:mapping.get(x,cfg.get('other','OTHER')) if pd.notna(x) else x)
            elif op=='coarsen':
                bins=int(cfg.get('bins',5)); x=pd.to_numeric(out[col],errors='coerce')
                if x.notna().sum() and x.nunique(dropna=True)>bins: out[col]=pd.qcut(x,q=bins,duplicates='drop').astype(str).where(x.notna(),None)
            elif op=='noise':
                x=pd.to_numeric(out[col],errors='coerce'); std=float(x.std(skipna=True)); std=std if np.isfinite(std) and std>0 else 1.0
                scale=float(cfg.get('scale',0.05))*std
                m=x.notna(); out.loc[m,col]=x[m]+rng.normal(0,scale,int(m.sum()))
            elif op=='timestamp_coarsen':
                unit=cfg.get('unit','D'); dt=pd.to_datetime(out[col],errors='coerce',utc=True); out[col]=dt.dt.floor(unit)
            elif op=='location_coarsen':
                # For categorical regions; coordinates require geo-indistinguishability module.
                chars=int(cfg.get('keep_chars',3)); out[col]=out[col].astype('string').str[:chars]
            else: raise ValueError(f'Unknown metadata operation {op!r} for {col}')
        return out
