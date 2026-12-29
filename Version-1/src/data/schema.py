from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import pandas as pd
REQUIRED_COLUMNS=("user_id","text","timestamp","platform","metadata","interaction","behavior")
@dataclass(frozen=True)
class NormalizedRecord:
    user_id: str
    text: str
    timestamp: pd.Timestamp
    platform: str
    metadata: dict[str,Any]
    interaction: dict[str,Any]
    behavior: dict[str,Any]
