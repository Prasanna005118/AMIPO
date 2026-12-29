#!/usr/bin/env python3
"""Six-family AMIPO ILI using the selected methodology and matched MATP-v3 GRU evaluation.

Stylometric remains conservatively held at its Phase-4 baseline because FASP v3
is LINKSOCIAL-bio-only and is not a compatible protected PAN20/Discord task.
Cross-platform uses LINKSOCIAL MAP plus the unchanged XSiteTraj Phase-4 result.
"""
from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

FAMILIES = {"stylometric","metadata","temporal","behavioural","cross_platform","multimodal"}

def read_json(p):
    if not p.is_file(): raise FileNotFoundError(f"Required input not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))

def norm(score, chance):
    if not np.isfinite(score) or not np.isfinite(chance) or not 0 <= chance < 1:
        raise ValueError(f"Invalid score/chance pair: {score}, {chance}")
    return float(np.clip((score-chance)/(1-chance),0,1))

def ili(scores, weights, alpha):
    weighted=sum(scores[k]*weights[k] for k in weights)
    maximum=max(scores.values())
    return {"ili":100*(alpha*maximum+(1-alpha)*weighted),
            "maximum_component":maximum,
            "maximum_families":[k for k,v in scores.items() if abs(v-maximum)<1e-12],
            "specialized_weighted_mean":weighted}

def phase4_family(phase4, family):
    vals=[float(x["normalized_leakage"]) for x in phase4.get("artifacts",[])
          if x.get("primary") and x.get("status")=="evaluated"
          and x.get("family")==family and x.get("normalized_leakage") is not None]
    if not vals: raise ValueError(f"No primary Phase-4 scores for {family}")
    return min(vals)

def cross_platform_phase4(phase4):
    link=xsite=None
    for x in phase4.get("artifacts",[]):
        if x.get("family")!="cross_platform" or not x.get("primary"): continue
        ds=str(x.get("dataset","")).lower()
        if ds=="linksocial": link=x
        elif ds=="xsitetraj": xsite=x
    if link is None or xsite is None:
        raise ValueError("Phase-4 needs primary LINKSOCIAL and XSiteTraj cross-platform artifacts.")
    return float(link["baseline"]), float(xsite["normalized_leakage"])

def macro_f1_predictions(path):
    if not path.is_file(): raise FileNotFoundError(path)
    df=pd.read_parquet(path)
    if not {"y_true","y_pred"}.issubset(df.columns):
        raise ValueError(f"{path} needs y_true/y_pred.")
    return float(f1_score(df.y_true.astype(int),df.y_pred.astype(int),average="macro",zero_division=0)),df

def phase8_classification(root,suite,folder,stem,key):
    if suite.get("results",{}).get(key,{}).get("status")!="completed":
        raise ValueError(f"Phase-8 result {key} is not completed.")
    d=root/"results/evaluation/phase8/attackers"/folder
    b,bdf=macro_f1_predictions(d/f"{stem}_original_test_predictions.parquet")
    p,pdf=macro_f1_predictions(d/f"{stem}_protected_test_predictions.parquet")
    if len(bdf)!=len(pdf) or not np.array_equal(bdf.y_true.to_numpy(),pdf.y_true.to_numpy()):
        raise ValueError(f"{key}: original/protected test labels do not align.")
    y=bdf.y_true.astype(int).to_numpy()
    majority=int(pd.Series(y).value_counts().idxmax())
    chance=float(f1_score(y,np.full_like(y,majority),average="macro",zero_division=0))
    if chance>=1: raise ValueError(f"{key}: degenerate majority-class chance baseline.")
    return norm(b,chance),norm(p,chance),{
        "status":"updated_matched_adaptive_phase8","metric":"normalized_macro_f1",
        "original_macro_f1":b,"protected_macro_f1":p,"chance_baseline":chance,"n_test":len(bdf)}

def matp_scores(root, comparison_path):
    report=read_json(comparison_path)
    profiles=tuple(report.get("profiles",()))
    seeds=tuple(int(s) for s in report.get("seeds",()))
    if set(profiles)!={"mild","moderate","strong"}:
        raise ValueError(f"Unexpected MATP-v3 profiles: {profiles}")
    if len(seeds)<2: raise ValueError("MATP-v3 needs its multi-seed paired GRU evaluation.")
    root_out=root/"results/evaluation/temporal_matp_v3_gru"
    baseline=[]; protected={p:[] for p in profiles}; per_seed={p:[] for p in profiles}
    for seed in seeds:
        sd=root_out/f"seed_{seed}"
        bp=sd/"baseline/test_predictions.parquet"
        b=pd.read_parquet(bp)
        required={"pair_index","label","prediction"}
        if not required.issubset(b.columns): raise ValueError(f"{bp} missing {required-set(b.columns)}")
        y=b.label.astype(int).to_numpy()
        majority=int(pd.Series(y).value_counts().idxmax())
        chance=float(f1_score(y,np.full_like(y,majority),average="macro",zero_division=0))
        if chance>=1: raise ValueError(f"MATP seed {seed}: degenerate chance baseline.")
        bmacro=float(f1_score(y,b.prediction.astype(int),average="macro",zero_division=0))
        bleak=norm(bmacro,chance); baseline.append(bleak)
        for profile in profiles:
            pp=sd/profile/"test_predictions.parquet"
            q=pd.read_parquet(pp)
            if not required.issubset(q.columns): raise ValueError(f"{pp} missing {required-set(q.columns)}")
            if not np.array_equal(b.pair_index.to_numpy(),q.pair_index.to_numpy()):
                raise ValueError(f"MATP {profile}, seed {seed}: pair indices differ.")
            if not np.array_equal(y,q.label.astype(int).to_numpy()):
                raise ValueError(f"MATP {profile}, seed {seed}: labels differ.")
            pmacro=float(f1_score(y,q.prediction.astype(int),average="macro",zero_division=0))
            pleak=norm(pmacro,chance); protected[profile].append(pleak)
            per_seed[profile].append({"seed":seed,"chance_macro_f1":chance,
                "baseline_macro_f1":bmacro,"protected_macro_f1":pmacro,
                "baseline_normalized_leakage":bleak,"protected_normalized_leakage":pleak,
                "delta_protected_minus_baseline":pleak-bleak,"n_test_pairs":len(y)})
    bmean=float(np.mean(baseline)); bstd=float(np.std(baseline,ddof=1)) if len(baseline)>1 else 0.
    return {p:{"baseline_leakage_mean":bmean,"baseline_leakage_std":bstd,
        "protected_leakage_mean":float(np.mean(protected[p])),
        "protected_leakage_std":float(np.std(protected[p],ddof=1)) if len(protected[p])>1 else 0.,
        "n_seeds":len(protected[p]),"per_seed":per_seed[p],
        "attacker":"paired Siamese-GRU; macro-F1 normalized against per-seed majority-class macro-F1",
        "pairing":"same test pair_index and labels for baseline/protected within each seed"}
        for p in profiles}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root",type=Path,default=Path("."))
    ap.add_argument("--phase4-json",default="results/evaluation/phase4/attacker_evaluation.json")
    ap.add_argument("--phase8-suite",default="results/evaluation/phase8/attackers/phase8_adaptive_attacker_suite.json")
    ap.add_argument("--metadata-summary",default="results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv")
    ap.add_argument("--temporal-comparison",default="results/evaluation/temporal_matp_v3_gru/multi_profile_comparison.json")
    ap.add_argument("--methodology-config",default="experiments/configs/ili_methodology.json")
    ap.add_argument("--alpha",type=float,default=0.5)
    ap.add_argument("--output-dir",default="results/evaluation/phase8/ili_full_matp_v3")
    a=ap.parse_args(); root=a.project_root.resolve()
    if not 0<=a.alpha<=1: raise ValueError("--alpha must be in [0,1].")
    phase4=read_json(root/a.phase4_json); suite=read_json(root/a.phase8_suite)
    method=read_json(root/a.methodology_config)
    meta_path=root/a.metadata_summary
    if not meta_path.is_file(): raise FileNotFoundError(meta_path)
    meta=pd.read_csv(meta_path)
    if not {"epsilon","baseline_leakage_mean","protected_leakage_mean","n_seeds"}.issubset(meta.columns):
        raise ValueError("Metadata summary is missing required columns.")
    if phase4.get("dataset_aggregation")!="min": raise ValueError("Phase-4 must use min aggregation.")
    if method.get("normalization")!="baseline" or method.get("dataset_aggregation")!="min" or method.get("cumulative_aggregation")!="hybrid5":
        raise ValueError("The selected ILI methodology configuration is not the expected baseline/min/hybrid5 method.")
    specialized=list(method["specialized_families"])
    weights={k:float(v) for k,v in method["family_weights"].items()}
    if set(specialized)!=set(weights) or any(v<0 for v in weights.values()) or not np.isclose(sum(weights.values()),1):
        raise ValueError("Invalid specialized weights.")
    styl=phase4_family(phase4,"stylometric")
    metadata_base=phase4_family(phase4,"metadata")
    if not np.allclose(meta.baseline_leakage_mean.astype(float),metadata_base,atol=1e-4,rtol=0):
        raise ValueError("Five-seed metadata baseline does not match min-aggregated Phase-4 metadata leakage.")
    beh_base,beh_prot,beh_cov=phase8_classification(root,suite,"behavioural","behavioural","behavioural_continuous")
    mm_base,mm_prot,mm_cov=phase8_classification(root,suite,"multimodal","multimodal","multimodal_embeddings")
    link_chance,xsite_leak=cross_platform_phase4(phase4)
    ic=suite.get("results",{}).get("unrestricted_ic_linksocial",{})
    if ic.get("status")!="completed": raise ValueError("Phase-8 Unrestricted IC LINKSOCIAL result missing.")
    link_base=norm(float(ic["original"]["test_ranking"]["map"]),link_chance)
    link_prot=norm(float(ic["protected"]["test_ranking"]["map"]),link_chance)
    cross_base=min(xsite_leak,link_base); cross_prot=min(xsite_leak,link_prot)
    temporal=matp_scores(root,root/a.temporal_comparison)
    baseline={"stylometric":styl,"metadata":metadata_base,
        "temporal":temporal["mild"]["baseline_leakage_mean"],
        "behavioural":beh_base,"cross_platform":cross_base,"multimodal":mm_base}
    coverage_common={
        "stylometric":{"status":"included_no_improvement_assumed","reason":"FASP v3 is LINKSOCIAL-bio-only; no compatible protected PAN20/Discord task."},
        "metadata":{"status":"updated_five_seed_adaptive_FA_LDP","metric":"normalized_leakage","baseline_leakage":metadata_base},
        "behavioural":beh_cov,
        "cross_platform":{"status":"updated_LINKSOCIAL_MAP_XSiteTraj_held_at_Phase4","chance_baseline":link_chance,
            "original_linksocial_leakage":link_base,"protected_linksocial_leakage":link_prot,
            "xsite_phase4_leakage":xsite_leak,"aggregation":"min across LINKSOCIAL and XSiteTraj"},
        "multimodal":mm_cov}
    out=root/a.output_dir; out.mkdir(parents=True,exist_ok=True)
    rows=[]; sensitivities=[]; alphas=[float(x) for x in method.get("alpha_values",np.linspace(0,1,11))]
    for _,mr in meta.iterrows():
        eps=float(mr.epsilon)
        for profile in ("mild","moderate","strong"):
            protected={"stylometric":styl,"metadata":float(mr.protected_leakage_mean),
                "temporal":temporal[profile]["protected_leakage_mean"],
                "behavioural":beh_prot,"cross_platform":cross_prot,"multimodal":mm_prot}
            bres=ili(baseline,weights,a.alpha); pres=ili(protected,weights,a.alpha)
            delta=pres["ili"]-bres["ili"]
            scenario=out/f"epsilon_{str(eps).replace('.','_')}"/profile
            scenario.mkdir(parents=True,exist_ok=True)
            coverage=dict(coverage_common)
            coverage["temporal"]={"status":"updated_matched_temporal_matp_v3_gru",
                **temporal[profile],"profile":profile,
                "warning":"MATP-v3 is a stochastic heuristic, not a formal DP mechanism."}
            pd.DataFrame([{"family":f,"baseline_normalized_leakage":baseline[f],
                "protected_normalized_leakage":protected[f],
                "delta_protected_minus_baseline":protected[f]-baseline[f],
                "coverage_status":coverage.get(f,{}).get("status","missing")} for f in sorted(FAMILIES)]).to_csv(scenario/"ili_family_scores.csv",index=False)
            sens=[]
            for alpha in alphas:
                br=ili(baseline,weights,alpha)["ili"]; pr=ili(protected,weights,alpha)["ili"]
                sens.append({"alpha":alpha,"baseline_ili":br,"protected_ili":pr,"delta":pr-br})
            sdf=pd.DataFrame(sens); sdf.insert(0,"metadata_epsilon",eps); sdf.insert(1,"temporal_profile",profile)
            sdf.to_csv(scenario/"ili_alpha_sensitivity.csv",index=False); sensitivities.extend(sdf.to_dict("records"))
            report={"generated_at_utc":datetime.now(timezone.utc).isoformat(),
                "status":"SIX_FAMILY_SLOTS_PRESENT_PARTIAL_MATCHED_PROTECTED_EVIDENCE",
                "six_family_slots_present":True,"complete_family_coverage":False,
                "matched_protected_evidence_complete":False,"strict_protocol_homogeneity":False,
                "alpha":a.alpha,"dataset_aggregation":"min","normalization":"baseline",
                "cumulative_aggregation":"hybrid5","specialized_families":specialized,
                "specialized_weights":weights,"metadata_epsilon":eps,"metadata_seed_count":int(mr.n_seeds),
                "temporal_profile":profile,"temporal_seed_count":temporal[profile]["n_seeds"],
                "baseline":{**bres,"family_scores":baseline},"protected":{**pres,"family_scores":protected},
                "delta_protected_minus_baseline":delta,"absolute_reduction_points":-delta,
                "lower_is_better":True,"coverage":coverage,
                "method_notes":[
                    "User-selected baseline normalization, hybrid5 aggregation, min dataset aggregation, and specialized weights are retained.",
                    "Temporal uses the latest MATP-v3 paired Siamese-GRU evaluation; baseline/protected share test pair indices per seed.",
                    "Temporal leakage uses macro-F1 normalized against each seed's majority-class macro-F1 chance baseline.",
                    "Mild, moderate, and strong MATP-v3 profiles are reported separately; no profile is selected automatically.",
                    "Stylometric is held at Phase-4 baseline because FASP v3's LINKSOCIAL biography task is not compatible with PAN20/Discord.",
                    "Cross-platform combines LINKSOCIAL MAP with unchanged XSiteTraj Phase-4 leakage using min aggregation.",
                    "Behavioural and multimodal use matched Phase-8 adaptive predictions; metadata uses the five-seed FA-LDP summary.",
                    "All six slots are populated, but protected evidence is incomplete and attacker protocols differ; this is not a homogeneous common-attacker benchmark.",
                    "MATP-v3 is experimental and has no formal differential-privacy guarantee."],
                "source_files":[a.phase4_json,a.phase8_suite,a.metadata_summary,a.temporal_comparison,a.methodology_config]}
            (scenario/"ili_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            rows.append({"metadata_epsilon":eps,"temporal_profile":profile,
                "baseline_ili":bres["ili"],"protected_ili":pres["ili"],
                "delta_protected_minus_baseline":delta,"absolute_reduction_points":-delta,
                "status":report["status"],"output_dir":str(scenario.relative_to(root))})
            print(f"epsilon={eps:g}, MATP={profile}: baseline ILI={bres['ili']:.4f} | protected ILI={pres['ili']:.4f} | delta={delta:+.4f}",flush=True)
    pd.DataFrame(rows).to_csv(out/"ili_scenario_comparison.csv",index=False)
    pd.DataFrame(sensitivities).to_csv(out/"ili_alpha_sensitivity_all.csv",index=False)
    (out/"ili_methodology.json").write_text(json.dumps(method,indent=2),encoding="utf-8")
    print(f"Final ILI summary: {out/'ili_scenario_comparison.csv'}")

if __name__=="__main__":
    main()
