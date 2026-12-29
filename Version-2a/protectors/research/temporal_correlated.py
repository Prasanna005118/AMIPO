from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class TemporalCorrelatedConfig:
    noise_scale: float = 60.0
    correlation: float = 0.85
    seed: int = 42
    preserve_sequence_order: bool = True
    min_gap: float = 0.0


class CorrelationAwareTemporalProtector:
    """AR(1) correlated perturbation for ordered timestamps or numeric sequences."""

    def __init__(self, config=None):
        self.config = config or TemporalCorrelatedConfig()
        if self.config.noise_scale < 0 or not -0.999 < self.config.correlation < 0.999:
            raise ValueError("Invalid noise parameters")
        self.rng = np.random.default_rng(self.config.seed)

    def _noise(self, n):
        e = self.rng.normal(0, self.config.noise_scale, n)
        z = np.empty(n)
        if n:
            z[0] = e[0]
        rho = self.config.correlation
        for i in range(1, n):
            z[i] = rho * z[i - 1] + np.sqrt(1 - rho * rho) * e[i]
        return z

    def transform(self, values):
        s = values.copy() if isinstance(values, pd.Series) else pd.Series(values)
        first = s.dropna().iloc[0] if s.notna().any() else None
        isdt = (pd.api.types.is_datetime64_any_dtype(s)
                or isinstance(first, (pd.Timestamp, np.datetime64)))
        if isdt:
            dt = pd.to_datetime(s, utc=True, errors="coerce")
            valid = dt.notna().to_numpy()
            x = dt.astype("int64").to_numpy(dtype=np.float64) / 1e9
            x[valid] += self._noise(int(valid.sum()))
            out = pd.Series(pd.to_datetime(x, unit="s", utc=True), index=s.index, name=s.name)
            out.loc[~valid] = pd.NaT
            if self.config.preserve_sequence_order:
                valid_values = out.loc[valid].sort_values(kind="stable").to_numpy()
                out.loc[valid] = valid_values
            return out

        x = pd.to_numeric(s, errors="raise").to_numpy(dtype=np.float64)
        y = x + self._noise(len(x))
        if self.config.preserve_sequence_order:
            y = np.maximum.accumulate(y)
        if self.config.min_gap > 0:
            for i in range(1, len(y)):
                y[i] = max(y[i], y[i - 1] + self.config.min_gap)
        return pd.Series(y, index=s.index, name=s.name)

    def transform_frame(self, frame, timestamp_column, group_column=None, order_column=None):
        if timestamp_column not in frame:
            raise KeyError(timestamp_column)
        out = frame.copy(deep=True)
        if group_column is None:
            out[timestamp_column] = self.transform(out[timestamp_column])
        else:
            for _, idx in out.groupby(group_column, sort=False).groups.items():
                part = out.loc[idx]
                if order_column:
                    part = part.sort_values(order_column, kind="stable")
                out.loc[part.index, timestamp_column] = self.transform(part[timestamp_column]).to_numpy()
        return out
