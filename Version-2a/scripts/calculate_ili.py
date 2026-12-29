#!/usr/bin/env python3
"""Calculate AMIPO baseline/protected ILI from saved Phase 4/8 artifacts.

This script does not train attackers. It reads the Phase 4 evaluator JSON,
Phase 8 adaptive comparison JSON, and the saved Phase 8 test prediction files.
It reports a PARTIAL ILI because stylometric, metadata, and temporal protected
predictions are not currently available under compatible Phase 8 protocols.

Run from project root:
  python scripts/calculate_ili.py --phase4-json results/evaluation/phase4/attacker_evaluation.json
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def read_json(path: Path):
    with path.open() as f: return json.load(f)


def normalized(score: float, chance: float) -> float:
    if not np.isfinite(score) or not np.isfinite(chance) or chance >= 1:
        raise ValueError(f"Invalid score/chance pair: {score}, {chance}")
    return float(np.clip((score - chance) / (1.0 - chance), 0.0, 1.0))


def macro_f1_from_predictions(path: Path) -> tuple[float, int]:
    if not path.exists(): raise FileNotFoundError(f"Required prediction file missing: {path}")
    df = pd.read_parquet(path)
    if not {"y_true", "y_pred"}.issubset(df.columns):
        raise ValueError(f"{path} must contain y_true and y_pred; got {list(df.columns)}")
    return float(f1_score(df.y_true.astype(int), df.y_pred.astype(int), average="macro", zero_division=0)), int(len(df))


def cross_platform_phase4_components(phase4: dict) -> tuple[float, float, float]:
    """Return (LINKSOCIAL chance baseline, XSiteTraj leakage, Phase4 family max)."""
    linksocial = None
    xsite = None
    for artifact in phase4.get("artifacts", []):
        if artifact.get("family") != "cross_platform":
            continue
        dataset = str(artifact.get("dataset", "")).lower()
        if dataset == "linksocial":
            linksocial = artifact
        elif dataset == "xsitetraj":
            xsite = artifact
    if linksocial is None or xsite is None:
        raise ValueError("Phase 4 JSON must contain both LINKSOCIAL and XSiteTraj cross-platform artifacts.")
    chance = float(linksocial["baseline"])
    xsite_leakage = float(xsite.get("normalized_leakage", normalized(float(xsite["score"]), float(xsite["baseline"]))))
    phase4_max = max(xsite_leakage, float(linksocial.get("normalized_leakage", normalized(float(linksocial["score"]), chance))))
    return chance, xsite_leakage, phase4_max


def ili(scores: dict[str, float], weights: dict[str, float], alpha: float) -> dict:
    missing = [k for k in weights if k not in scores]
    if missing: raise ValueError(f"Missing specialized family scores: {missing}")
    total_w = sum(weights.values())
    if total_w <= 0: raise ValueError("Specialized family weights must sum to > 0")
    weighted = sum(scores[k] * weights[k] for k in weights) / total_w
    maximum = max(scores.values())
    max_families = [k for k,v in scores.items() if abs(v-maximum) < 1e-12]
    value = 100.0 * (alpha * maximum + (1.0-alpha) * weighted)
    return {"ili": value, "maximum_component": maximum, "maximum_families": max_families,
            "specialized_weighted_mean": weighted}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--phase4-json', default='results/evaluation/phase4/attacker_evaluation.json')
    ap.add_argument('--phase8-suite', default='results/evaluation/phase8/attackers/phase8_adaptive_attacker_suite.json')
    ap.add_argument('--phase8-attackers-dir', default='results/evaluation/phase8/attackers')
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--output-dir', default='results/evaluation/phase8/ili')
    args=ap.parse_args()
    root=Path(args.project_root).resolve()
    phase4=read_json(root/args.phase4_json)
    suite=read_json(root/args.phase8_suite)
    suite_results=suite.get('results',{})
    base_phase4={k:float(v) for k,v in phase4['family_scores'].items()}
    alpha_rows=phase4.get('alpha_sweep') or []
    if not alpha_rows: raise ValueError('Phase 4 alpha_sweep is missing; cannot recover specialized family weights.')
    weights={k:float(v) for k,v in alpha_rows[0]['specialized_weights'].items()}
    alpha=float(args.alpha)
    if not 0<=alpha<=1: raise ValueError('--alpha must be between 0 and 1')

    # Start from Phase 4 family scores. Replace only families with compatible
    # Phase 8 original/protected comparisons; leave unavailable families unchanged
    # and explicitly mark the result partial.
    base=base_phase4.copy(); protected=base_phase4.copy(); coverage={}
    chance_macro=1.0/3.0  # prior-only macro-F1 for balanced binary pair classification
    pred_dir=root/args.phase8_attackers_dir

    for family, folder, stem in [
        ('behavioural','behavioural','behavioural'),
        ('multimodal','multimodal','multimodal')]:
        result_key='behavioural_continuous' if family=='behavioural' else 'multimodal_embeddings'
        result=suite_results.get(result_key,{})
        if result.get('status')!='completed':
            coverage[family]={'status':'not_updated','reason':f'{result_key} missing or not completed'}
            continue
        orig_path=pred_dir/folder/f'{stem}_original_test_predictions.parquet'
        prot_path=pred_dir/folder/f'{stem}_protected_test_predictions.parquet'
        orig_f1,n0=macro_f1_from_predictions(orig_path)
        prot_f1,n1=macro_f1_from_predictions(prot_path)
        if n0!=n1: raise ValueError(f'{family}: original/protected test row counts differ ({n0} vs {n1})')
        orig_df = pd.read_parquet(orig_path)
        prot_df = pd.read_parquet(prot_path)
        if not np.array_equal(orig_df['y_true'].to_numpy(), prot_df['y_true'].to_numpy()):
            raise ValueError(f'{family}: original/protected y_true ordering differs; refusing unmatched ILI comparison')
        base[family]=normalized(orig_f1,chance_macro)
        protected[family]=normalized(prot_f1,chance_macro)
        coverage[family]={'status':'updated_from_matched_phase8_predictions','metric':'macro_f1',
                          'chance_baseline':chance_macro,'original_macro_f1':orig_f1,
                          'protected_macro_f1':prot_f1,'n_test':n0,
                          'original_prediction_file':str(orig_path.relative_to(root)),
                          'protected_prediction_file':str(prot_path.relative_to(root))}

    # LINKSOCIAL Unrestricted IC ranking: use MAP, not pair-classification F1/AUC.
    ic=suite_results.get('unrestricted_ic_linksocial',{})
    link_baseline_chance, xsite_phase4_leakage, phase4_cross_platform_max = cross_platform_phase4_components(phase4)
    if ic.get('status')=='completed':
        original_map=float(ic['original']['test_ranking']['map'])
        protected_map=float(ic['protected']['test_ranking']['map'])
        link_base=normalized(original_map,link_baseline_chance)
        link_prot=normalized(protected_map,link_baseline_chance)
        # Recompute the family max from its dataset components. Do not reuse the
        # Phase 4 family maximum for the protected arm: that would retain the
        # old LINKSOCIAL leakage and mask the Phase 8 protected MAP improvement.
        base['cross_platform']=max(xsite_phase4_leakage,link_base)
        protected['cross_platform']=max(xsite_phase4_leakage,link_prot)
        coverage['cross_platform']={'status':'updated_LINKSOCIAL_component_XSiteTraj_held_at_Phase4',
            'metric':'MAP','chance_baseline':link_baseline_chance,
            'original_map':original_map,'protected_map':protected_map,
            'original_linksocial_normalized_leakage':link_base,
            'protected_linksocial_normalized_leakage':link_prot,
            'eligible_queries_original':ic['original']['test_ranking'].get('eligible_queries'),
            'eligible_queries_protected':ic['protected']['test_ranking'].get('eligible_queries'),
            'xsite_phase4_normalized_leakage':xsite_phase4_leakage,
            'baseline_family_normalized_leakage':base['cross_platform'],
            'protected_family_normalized_leakage':protected['cross_platform'],
            'aggregation':'max across LINKSOCIAL and unchanged XSiteTraj Phase4 component'}
    else:
        coverage['cross_platform']={'status':'not_updated','reason':'Unrestricted IC ranking comparison unavailable'}

    # Stylometric, metadata, and temporal have no compatible protected Phase 8
    # family score in this pipeline. Preserve Phase 4 scores and flag as held.
    for family in ('stylometric','metadata','temporal'):
        coverage[family]={'status':'held_at_Phase4_baseline_no_compatible_protected_result'}

    base_result=ili(base,weights,alpha); prot_result=ili(protected,weights,alpha)
    delta=prot_result['ili']-base_result['ili']
    complete=False
    out=root/args.output_dir; out.mkdir(parents=True,exist_ok=True)
    family_rows=[]
    for family in base:
        family_rows.append({'family':family,'matched_baseline_normalized_leakage':base[family],
                            'protected_or_held_normalized_leakage':protected[family],
                            'delta_protected_minus_baseline':protected[family]-base[family],
                            'coverage_status':coverage.get(family,{}).get('status','unknown')})
    pd.DataFrame(family_rows).to_csv(out/'ili_family_scores.csv',index=False)
    sensitivity=[]
    for a in np.linspace(0,1,11):
        bi=ili(base,weights,float(a))['ili']; pi=ili(protected,weights,float(a))['ili']
        sensitivity.append({'alpha':float(a),'matched_baseline_ili':bi,'protected_partial_ili':pi,
                            'delta_protected_minus_baseline':pi-bi})
    pd.DataFrame(sensitivity).to_csv(out/'ili_alpha_sensitivity.csv',index=False)
    report={'generated_at_utc':datetime.now(timezone.utc).isoformat(),
            'status':'PROVISIONAL_PARTIAL_ILI', 'complete':complete,
            'method':'Phase 4 normalized-leakage family aggregation; Phase 8 matched adaptive predictions replace behavioural and multimodal family scores; LINKSOCIAL cross-platform component updated using MAP; unavailable stylometric/metadata/temporal held at Phase 4 values.',
            'alpha':alpha,'dataset_aggregation':phase4.get('dataset_aggregation'),
            'specialized_weights':weights,'matched_baseline':{**base_result,'family_scores':base},
            'protected_partial':{**prot_result,'family_scores':protected},
            'delta_protected_minus_baseline':delta,'lower_is_better':True,
            'coverage':coverage,'source_files':[args.phase4_json,args.phase8_suite]}
    (out/'ili_report.json').write_text(json.dumps(report,indent=2))
    print(f"ILI outputs written to: {out}")
    print(f"Status: {report['status']} (not a complete AMIPO ILI)")
    print(f"Matched Phase 8 baseline ILI: {base_result['ili']:.4f}")
    print(f"Protected partial ILI: {prot_result['ili']:.4f}")
    print(f"Delta (protected - baseline): {delta:+.4f} points")
    print('Families not updated:', ', '.join(k for k,v in coverage.items() if v['status'].startswith('held_at') or v['status']=='not_updated'))

if __name__=='__main__': main()
