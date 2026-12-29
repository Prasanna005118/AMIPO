from __future__ import annotations
from abc import ABC, abstractmethod
import pandas as pd

class Protector(ABC):
    name = "base"
    def __init__(self, seed=42): self.seed=int(seed)
    @abstractmethod
    def transform(self, frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
        """Return a protected copy; never mutate the caller's frame."""
