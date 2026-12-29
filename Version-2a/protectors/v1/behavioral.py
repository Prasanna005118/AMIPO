from __future__ import annotations
import numpy as np
import pandas as pd

class BehavioralProtector:
    name='v1_behavioral'
    def __init__(self,seed=42): self.seed=int(seed)
    def transform(self,frame:pd.DataFrame,feature_columns:list[str],mode='coarsen',bins=5,noise_scale=0.05,drop_fraction=0.1,fill_value=0.0):
        out=frame.copy(); rng=np.random.default_rng(self.seed)
        if mode=='drop':
            n=min(len(feature_columns),int(np.ceil(len(feature_columns)*drop_fraction)))
            if n: out.loc[:,rng.choice(feature_columns,n,replace=False)]=fill_value
        elif mode in ('coarsen','noise','random_perturb'):
            for c in feature_columns:
                if c not in out: continue
                x=pd.to_numeric(out[c],errors='coerce'); mask=x.notna()
                if mode=='coarsen' and x.nunique(dropna=True)>bins:
                    out[c]=pd.qcut(x,q=bins,labels=False,duplicates='drop').astype('float64')
                elif mode=='noise':
                    scale=float(x.std() or 1.0)*float(noise_scale); out.loc[mask,c]=x[mask]+rng.normal(0,scale,int(mask.sum()))
                elif mode=='random_perturb':
                    vals=x[mask].to_numpy().copy(); rng.shuffle(vals); out.loc[mask,c]=vals
        else: raise ValueError(f'Unknown behavioral mode: {mode}')
        return out
