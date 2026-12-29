from dataclasses import dataclass, field
from typing import Mapping
import numpy as np
import pandas as pd

@dataclass
class MetadataLDPConfig:
    epsilon: float = 1.0
    seed: int = 42
    numeric_bounds: Mapping[str, tuple[float,float]] = field(default_factory=dict)
    numeric_columns: tuple[str,...] = ()
    categorical_columns: tuple[str,...] = ()
    numeric_epsilon: float | None = None
    categorical_epsilon: float | None = None

class MetadataLDPProtector:
    """Bounded numeric Laplace noise and categorical randomized response.
    Epsilon is per field unless caller explicitly allocates a composed budget.
    """
    def __init__(self, config):
        if config.epsilon <= 0: raise ValueError("epsilon must be > 0")
        self.config=config; self.rng=np.random.default_rng(config.seed)

    def transform(self, frame):
        out=frame.copy(deep=True)
        en=self.config.numeric_epsilon or self.config.epsilon
        ec=self.config.categorical_epsilon or self.config.epsilon
        if en <= 0 or ec <= 0: raise ValueError("field epsilons must be > 0")
        for c in self.config.numeric_columns:
            if c not in out: raise KeyError(c)
            if c not in self.config.numeric_bounds: raise ValueError(f"Explicit bounds required for {c}")
            lo,hi=self.config.numeric_bounds[c]
            if not np.isfinite([lo,hi]).all() or hi <= lo: raise ValueError(f"Invalid bounds for {c}")
            v=pd.to_numeric(out[c],errors="raise").to_numpy(float)
            v=np.clip(v,lo,hi)
            out[c]=np.clip(v+self.rng.laplace(0,(hi-lo)/en,len(v)),lo,hi)
        for c in self.config.categorical_columns:
            if c not in out: raise KeyError(c)
            s=out[c].astype(object); domain=sorted(s.dropna().unique().tolist(),key=str); k=len(domain)
            if k < 2: continue
            p=np.exp(ec)/(np.exp(ec)+k-1); dom=np.asarray(domain,dtype=object); vals=[]
            for v in s:
                if pd.isna(v) or self.rng.random() < p: vals.append(v)
                else: vals.append(self.rng.choice(dom[dom != v]))
            out[c]=vals
        return out
