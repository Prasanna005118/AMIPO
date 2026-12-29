from dataclasses import dataclass
import numpy as np


@dataclass
class BehavioralSequenceConfig:
    noise_scale: float = 0.05
    smoothing: float = 0.25
    seed: int = 42
    preserve_mean: bool = True
    preserve_std: bool = True


class BehavioralSequenceProtector:
    """Sequence-level feature perturbation with approximate moment preservation; not DP."""

    def __init__(self, config=None):
        self.config = config or BehavioralSequenceConfig()
        if self.config.noise_scale < 0 or not 0 <= self.config.smoothing < 1:
            raise ValueError("Invalid parameters")
        self.rng = np.random.default_rng(self.config.seed)

    def transform(self, sequence):
        x = np.asarray(sequence, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Expected finite 2D events-by-features array")
        if len(x) == 0:
            return x.copy()
        mu = x.mean(0)
        sd = x.std(0)
        scale = np.where(sd > 1e-12, sd, 1.0)
        z = (x - mu) / scale + self.rng.normal(self.config.noise_scale * 0, self.config.noise_scale, x.shape)
        a = self.config.smoothing
        for i in range(1, len(z)):
            z[i] = a * z[i - 1] + (1 - a) * z[i]
        if self.config.preserve_mean:
            z -= z.mean(0)
        if self.config.preserve_std:
            zs = z.std(0)
            z *= np.divide(1, zs, out=np.ones_like(zs), where=zs > 1e-12)
        return z * scale + mu

    def transform_many(self, sequences):
        return [self.transform(x) for x in sequences]
