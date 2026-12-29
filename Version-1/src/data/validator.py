from __future__ import annotations
from typing import Iterable
import pandas as pd
from .schema import REQUIRED_COLUMNS
class SchemaValidationError(ValueError): pass
def validate_dataframe(df: pd.DataFrame, required_columns: Iterable[str]=REQUIRED_COLUMNS, require_nonempty: bool=True) -> None:
    if not isinstance(df,pd.DataFrame): raise TypeError("Expected a pandas DataFrame.")
    required_columns=tuple(required_columns); missing=[c for c in required_columns if c not in df.columns]
    if missing: raise SchemaValidationError(f"Missing required columns: {missing}")
    if require_nonempty and df.empty: raise SchemaValidationError("Dataset is empty.")
    for c in ("user_id","text","platform"):
        if df[c].isna().any(): raise SchemaValidationError(f"Column '{c}' contains null values.")
        if (df[c].astype(str).str.len()==0).any(): raise SchemaValidationError(f"Column '{c}' contains empty values.")
    if pd.to_datetime(df["timestamp"],errors="coerce").isna().any(): raise SchemaValidationError("Column 'timestamp' contains invalid values.")
def validation_report(df: pd.DataFrame)->dict:
    try: validate_dataframe(df); valid,errors=True,[]
    except (TypeError,SchemaValidationError) as e: valid,errors=False,[str(e)]
    return {"valid":valid,"rows":len(df),"columns":list(df.columns),"unique_users":int(df.user_id.nunique()) if "user_id" in df else 0,"platforms":sorted(df.platform.astype(str).unique().tolist()) if "platform" in df else [],"errors":errors}
