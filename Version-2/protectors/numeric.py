from __future__ import annotations
import numpy as np
import pandas as pd
from protectors.base import Protector

class GaussianNoiseProtector(Protector):
    name="gaussian_noise"
    def __init__(self, sigma=0.1, seed=42):
        super().__init__(seed); self.sigma=float(sigma)
        if self.sigma<0: raise ValueError("sigma must be >= 0")
    def transform(self, frame, feature_columns):
        out=frame.copy()
        rng=np.random.default_rng(self.seed)
        for c in feature_columns:
            x=pd.to_numeric(out[c],errors="coerce")
            scale=float(x.std(skipna=True))
            if not np.isfinite(scale) or scale==0: scale=1.0
            mask=x.notna()
            out.loc[mask,c]=x.loc[mask]+rng.normal(0,self.sigma*scale,int(mask.sum()))
        return out

class FeatureDropoutProtector(Protector):
    name="feature_dropout"
    def __init__(self, drop_fraction=0.1, seed=42, fill_value=0.0):
        super().__init__(seed); self.drop_fraction=float(drop_fraction); self.fill_value=float(fill_value)
        if not 0<=self.drop_fraction<=1: raise ValueError("drop_fraction must be in [0,1]")
    def transform(self, frame, feature_columns):
        out=frame.copy()
        if not feature_columns or self.drop_fraction==0: return out
        rng=np.random.default_rng(self.seed)
        count=int(np.ceil(len(feature_columns)*self.drop_fraction))
        chosen=rng.choice(feature_columns,size=min(count,len(feature_columns)),replace=False)
        out.loc[:,chosen]=self.fill_value
        return out

class FeatureQuantizationProtector(Protector):
    name="feature_quantization"
    def __init__(self, bins=16, seed=42):
        super().__init__(seed); self.bins=int(bins)
        if self.bins<2: raise ValueError("bins must be >=2")
    def transform(self, frame, feature_columns):
        out=frame.copy()
        for c in feature_columns:
            x=pd.to_numeric(out[c],errors="coerce")
            if x.nunique(dropna=True)<=self.bins: continue
            # Quantile bins avoid domination by long-tailed features.
            q=pd.qcut(x, q=self.bins, labels=False, duplicates="drop")
            out[c]=q.astype("float64")
        return out
