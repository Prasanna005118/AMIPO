from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def read_frame(path):
    p=Path(path); p=p if p.is_absolute() else ROOT/p
    if not p.exists(): raise FileNotFoundError(p)
    return pd.read_parquet(p) if p.suffix.lower() in {".parquet",".pq"} else pd.read_csv(p)

def numeric_utility(a,b,cols):
    rows=[]
    for c in cols:
        x=pd.to_numeric(a[c],errors="coerce").to_numpy(float)
        y=pd.to_numeric(b[c],errors="coerce").to_numpy(float)
        ok=np.isfinite(x)&np.isfinite(y)
        if not ok.any(): continue
        sd=float(np.std(x[ok]))
        rows.append({"feature":c,"nrmse":float(np.sqrt(np.mean((x[ok]-y[ok])**2))/(sd if sd>1e-12 else 1.0)),
                     "correlation":float(np.corrcoef(x[ok],y[ok])[0,1]) if np.std(x[ok])>0 and np.std(y[ok])>0 else None})
    return {"feature_count":len(rows),
            "mean_nrmse":float(np.mean([r["nrmse"] for r in rows])) if rows else None,
            "mean_correlation":float(np.nanmean([r["correlation"] for r in rows if r["correlation"] is not None])) if any(r["correlation"] is not None for r in rows) else None,
            "per_feature":rows}

def compare_frames(name,cfg):
    original=read_frame(cfg["original"]); protected=read_frame(cfg["protected"])
    keys=cfg.get("keys",[])
    result={"protector":name,"original_rows":len(original),"protected_rows":len(protected),
            "status":"audited","checks":{}}
    if len(original)!=len(protected):
        result["status"]="invalid"; result["error"]="Row counts differ"; return result
    if keys:
        for k in keys:
            if k not in original or k not in protected:
                result["status"]="invalid"; result["error"]=f"Missing alignment key: {k}"; return result
        if original.duplicated(keys).any() or protected.duplicated(keys).any():
            result["status"]="invalid"; result["error"]=f"Duplicate alignment keys: {keys}"; return result
        left=original[keys].astype(str).reset_index(drop=True)
        right=protected[keys].astype(str).reset_index(drop=True)
        if not left.equals(right):
            # Compare key sets, but never silently reorder protected rows.
            if set(map(tuple,left.to_numpy())) != set(map(tuple,right.to_numpy())):
                result["status"]="invalid"; result["error"]="Alignment key populations differ"; return result
            result["checks"]["row_order"]="different; align by keys before any row-wise comparison"
            original=original.set_index(keys).sort_index()
            protected=protected.set_index(keys).sort_index()
        else: result["checks"]["row_order"]="identical"
    else:
        result["checks"]["alignment"]="no keys supplied; row-wise comparisons are not certified"
    result["checks"]["split_consistency"]=None
    split=cfg.get("split_column","split")
    if split in original and split in protected:
        same=original[split].astype(str).reset_index(drop=True).equals(protected[split].astype(str).reset_index(drop=True))
        result["checks"]["split_consistency"]=bool(same)
        if not same:
            result["status"]="invalid"; result["error"]="Split membership/order differs"
            return result
    elif cfg.get("require_split",False):
        result["status"]="invalid"; result["error"]="Required split column unavailable"; return result
    cols=cfg.get("numeric_columns")
    if cols is None:
        excluded=set(keys+[split,"label","pair_id","identity_a","identity_b","unified_user_id"])
        cols=[c for c in original.columns if c in protected.columns and c not in excluded
              and pd.api.types.is_numeric_dtype(original[c]) and pd.api.types.is_numeric_dtype(protected[c])]
    missing=[c for c in cols if c not in original or c not in protected]
    if missing:
        result["status"]="invalid"; result["error"]=f"Numeric columns missing: {missing}"; return result
    if cols:
        result["checks"]["numeric_distortion"]=numeric_utility(original,protected,cols)
    textcol=cfg.get("text_column")
    if textcol:
        x=original[textcol].fillna("").astype(str); y=protected[textcol].fillna("").astype(str)
        result["checks"]["text_utility"]={
            "changed_fraction":float((x!=y).mean()),
            "mean_original_chars":float(x.str.len().mean()),
            "mean_protected_chars":float(y.str.len().mean()),
            "mean_length_ratio":float(np.mean((y.str.len()+1)/(x.str.len()+1)))}
    seqcol=cfg.get("sequence_column")
    if seqcol:
        lengths=[]; order_violations=0; invalid=0; changed=0; deltas=[]
        for x,y in zip(original[seqcol],protected[seqcol]):
            try:
                ax=np.asarray(x,dtype=float).reshape(-1); by=np.asarray(y,dtype=float).reshape(-1)
                if len(ax)!=len(by): invalid+=1; continue
                lengths.append(len(ax)); changed+=int(not np.allclose(ax,by,equal_nan=True))
                if len(by)>1: order_violations+=int(np.any(np.diff(by)<0))
                ok=np.isfinite(ax)&np.isfinite(by)
                if ok.any(): deltas.extend(np.abs(by[ok]-ax[ok]).tolist())
            except Exception: invalid+=1
        result["checks"]["sequence_utility"]={"sequences":len(original),"invalid_or_length_mismatch":invalid,
            "changed_sequences":changed,"order_violating_sequences":order_violations,
            "mean_absolute_displacement":float(np.mean(deltas)) if deltas else None}
    return result

def main():
    p=argparse.ArgumentParser(description="Audit original/protected artifact integrity and descriptive utility.")
    p.add_argument("--config",default="config/phase6_artifacts.json")
    p.add_argument("--output",default="results/evaluation/phase6/artifact_audit.json")
    a=p.parse_args()
    cfgp=Path(a.config); cfgp=cfgp if cfgp.is_absolute() else ROOT/cfgp
    cfg=json.loads(cfgp.read_text())
    records=[]
    for name,item in cfg["artifacts"].items():
        try: records.append(compare_frames(name,item))
        except Exception as e: records.append({"protector":name,"status":"error","error":repr(e)})
    out={"stage":"artifact_integrity_and_descriptive_utility_only",
         "warning":"This audit does NOT measure attacker leakage, downstream task utility, formal DP, or ILI.",
         "records":records}
    dest=Path(a.output); dest=dest if dest.is_absolute() else ROOT/dest
    dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(json.dumps(out,indent=2,default=str))
    print(json.dumps({"output":str(dest),"statuses":{r["protector"]:r["status"] for r in records}},indent=2))
    if any(r["status"]!="audited" for r in records): raise SystemExit(2)
if __name__=="__main__": main()
