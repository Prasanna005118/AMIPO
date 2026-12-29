from __future__ import annotations
import numpy as np
import pandas as pd

class CrossPlatformProtector:
    """Representation-level obfuscation. Does not claim a formal privacy guarantee."""
    name='v1_cross_platform'
    def __init__(self,seed=42): self.seed=int(seed)
    def transform(self,frame:pd.DataFrame,feature_columns:list[str],mode='quantize',strength=0.1,bins=8):
        out=frame.copy(); rng=np.random.default_rng(self.seed)
        for c in feature_columns:
            if c not in out: continue
            x=pd.to_numeric(out[c],errors='coerce'); mask=x.notna()
            if mode=='quantize' and x.nunique(dropna=True)>bins:
                out[c]=pd.qcut(x,q=bins,labels=False,duplicates='drop').astype('float64')
            elif mode=='noise':
                scale=float(x.std() or 1.0)*float(strength); out.loc[mask,c]=x[mask]+rng.normal(0,scale,int(mask.sum()))
            elif mode=='permute':
                vals=x[mask].to_numpy().copy(); rng.shuffle(vals); out.loc[mask,c]=vals
            else: raise ValueError(f'Unknown cross-platform mode: {mode}')
        return out
