from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from protectors.numeric import GaussianNoiseProtector, FeatureDropoutProtector, FeatureQuantizationProtector

ROOT=Path(__file__).resolve().parents[1]
PROTECTORS={
 "gaussian_noise":GaussianNoiseProtector,
 "feature_dropout":FeatureDropoutProtector,
 "feature_quantization":FeatureQuantizationProtector,
}

def numeric_features(frame, excluded):
    return [c for c in frame.select_dtypes(include=[np.number]).columns if c not in excluded]

def feature_utility(original, protected, columns):
    rows=[]
    for c in columns:
        a=pd.to_numeric(original[c],errors="coerce").to_numpy(float)
        b=pd.to_numeric(protected[c],errors="coerce").to_numpy(float)
        valid=np.isfinite(a)&np.isfinite(b)
        if not valid.any(): continue
        denom=np.std(a[valid])
        nrmse=float(np.sqrt(np.mean((a[valid]-b[valid])**2))/(denom if denom>1e-12 else 1.0))
        corr=float(np.corrcoef(a[valid],b[valid])[0,1]) if np.std(a[valid])>0 and np.std(b[valid])>0 else float("nan")
        rows.append({"feature":c,"nrmse":nrmse,"correlation":corr})
    if not rows: return {"mean_nrmse":None,"mean_correlation":None,"features":0}
    return {"mean_nrmse":float(np.nanmean([r["nrmse"] for r in rows])),
            "mean_correlation":float(np.nanmean([r["correlation"] for r in rows])),
            "features":len(rows),"per_feature":rows}

def main():
    p=argparse.ArgumentParser(description="Apply a numeric feature protector and quantify feature distortion.")
    p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    p.add_argument("--protector",choices=sorted(PROTECTORS),required=True)
    p.add_argument("--params",default="{}"); p.add_argument("--exclude",default="label,split,pair_id")
    a=p.parse_args()
    src=Path(a.input); src=src if src.is_absolute() else ROOT/src
    dst=Path(a.output); dst=dst if dst.is_absolute() else ROOT/dst
    df=pd.read_parquet(src) if src.suffix==".parquet" else pd.read_csv(src)
    excluded={x.strip() for x in a.exclude.split(",")}
    cols=numeric_features(df,excluded)
    protector=PROTECTORS[a.protector](**json.loads(a.params))
    protected=protector.transform(df,cols)
    dst.parent.mkdir(parents=True,exist_ok=True)
    (protected.to_parquet(dst,index=False) if dst.suffix==".parquet" else protected.to_csv(dst,index=False))
    report={"protector":a.protector,"params":json.loads(a.params),"input":str(src),
            "output":str(dst),"rows":len(df),"feature_columns":cols,
            "feature_utility":feature_utility(df,protected,cols),
            "warning":"Feature distortion is not downstream task utility or privacy leakage. Re-run the applicable attacker on this protected artifact before claiming protection effectiveness."}
    dst.with_suffix(dst.suffix+".utility.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
