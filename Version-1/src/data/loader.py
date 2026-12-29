from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import pandas as pd
from .schema import REQUIRED_COLUMNS
from .validator import validate_dataframe
def _structured(value: Any)->dict:
    if value is None: return {}
    if isinstance(value,dict): return value
    if isinstance(value,float) and pd.isna(value): return {}
    if isinstance(value,str):
        value=value.strip()
        if not value: return {}
        try:
            parsed=json.loads(value); return parsed if isinstance(parsed,dict) else {"value":parsed}
        except json.JSONDecodeError: return {"value":value}
    return {"value":value}
def normalize_dataframe(df: pd.DataFrame, validate: bool=True)->pd.DataFrame:
    if not isinstance(df,pd.DataFrame): raise TypeError("Expected pandas DataFrame.")
    result=df.copy(); aliases={"user":"user_id","uid":"user_id","body":"text","content":"text","time":"timestamp","date":"timestamp","source":"platform"}
    result.rename(columns={k:v for k,v in aliases.items() if k in result.columns},inplace=True)
    missing=[c for c in REQUIRED_COLUMNS if c not in result.columns]
    if missing: raise ValueError(f"Missing columns {missing}. Required normalized fields are user_id, text, timestamp, platform, metadata, interaction, behavior.")
    result["user_id"]=result.user_id.astype(str); result["text"]=result.text.astype(str); result["timestamp"]=pd.to_datetime(result.timestamp,errors="coerce",utc=True); result["platform"]=result.platform.astype(str)
    for c in ("metadata","interaction","behavior"): result[c]=result[c].map(_structured)
    if validate: validate_dataframe(result)
    return result.loc[:,list(REQUIRED_COLUMNS)]
def load_dataset(source: str|Path|pd.DataFrame, validate: bool=True)->pd.DataFrame:
    if isinstance(source,pd.DataFrame): return normalize_dataframe(source,validate)
    path=Path(source).expanduser()
    if not path.exists(): raise FileNotFoundError(f"Dataset file not found: {path}")
    if path.suffix.lower()==".csv": raw=pd.read_csv(path)
    elif path.suffix.lower()==".json":
        payload=json.loads(path.read_text(encoding="utf-8")); raw=pd.DataFrame(payload if isinstance(payload,list) else payload.get("records",[payload]) if isinstance(payload,dict) else [])
    elif path.suffix.lower()==".jsonl": raw=pd.read_json(path,lines=True)
    else: raise ValueError("Supported formats are .csv, .json and .jsonl.")
    return normalize_dataframe(raw,validate)
