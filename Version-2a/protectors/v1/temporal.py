from __future__ import annotations
import pandas as pd
import numpy as np

class TemporalProtector:
    name="v1_temporal"
    def __init__(self, seed=42): self.seed=int(seed)
    def transform(self, frame: pd.DataFrame, timestamp_columns: list[str], mode='round', frequency='1h', jitter_seconds=0):
        out=frame.copy(); rng=np.random.default_rng(self.seed)
        for c in timestamp_columns:
            if c not in out: continue
            dt=pd.to_datetime(out[c],errors='coerce',utc=True)
            if mode in ('round','window','day_hour'): dt=dt.dt.floor(frequency)
            elif mode=='perturb':
                sec=int(jitter_seconds)
                if sec<0: raise ValueError('jitter_seconds must be >= 0')
                offsets=rng.integers(-sec,sec+1,len(dt)) if sec else np.zeros(len(dt),dtype=int)
                dt=dt+pd.to_timedelta(offsets,unit='s')
            else: raise ValueError(f'Unknown temporal mode: {mode}')
            out[c]=dt
        return out
    def aggregate(self, frame: pd.DataFrame, timestamp_column: str, value_columns: list[str], frequency='1h'):
        x=frame.copy(); x[timestamp_column]=pd.to_datetime(x[timestamp_column],errors='coerce',utc=True)
        x=x.dropna(subset=[timestamp_column]).set_index(timestamp_column)
        return x[value_columns].resample(frequency).mean().reset_index()
