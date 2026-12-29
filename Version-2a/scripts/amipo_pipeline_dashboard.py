#!/usr/bin/env python3
"""AMIPO research results dashboard (read-only).

Run from the AMIPO project root:
  python scripts/amipo_pipeline_dashboard.py

Optional:
  --project-root . --run-id 20261229_165458
  --output-dir results/dashboard_20261229_165458

The script reads existing JSON/CSV artifacts, creates a self-contained HTML
research dashboard, SVG charts, CSV/JSON inventories, and a terminal report.
It never runs experiments or modifies source results.
"""
from __future__ import annotations
import argparse, base64, csv, html, json, math, re, statistics, sys
from pathlib import Path
from datetime import datetime
from typing import Any

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(f"Missing dependency. Install with: pip install pandas ({exc})")

DEFAULT_RUN = "20261229_165458"

# Paths are explicit so the dashboard prioritizes the final research evidence.
ARTIFACTS = [
    ("Final ILI comparison", "results/evaluation/phase8/ili_full_matp_v3/ili_scenario_comparison.csv", "csv", "headline"),
    ("Final utility report", "results/evaluation/final_amipo_utility/utility_report.json", "json", "headline"),
    ("Phase 8 utility summary", "results/evaluation/phase8/phase8_utility_summary.csv", "csv", "headline"),
    ("Phase 4 baseline attacker evaluation", "results/evaluation/phase4/attacker_evaluation.json", "json", "attacker"),
    ("Phase 8 adaptive attacker suite", "results/evaluation/phase8/attackers/phase8_adaptive_attacker_suite.json", "json", "attacker"),
    ("Metadata FA-LDP adaptive summary", "results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv", "csv", "protector"),
    ("Metadata FA-LDP per-seed results", "results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_per_seed.csv", "csv", "protector"),
    ("MATP-v3 aggregate metrics", "results/evaluation/temporal_matp_v3_gru/aggregate_metrics.csv", "csv", "protector"),
    ("MATP-v3 profile comparison", "results/evaluation/temporal_matp_v3_gru/multi_profile_comparison.json", "json", "protector"),
    ("Pre-protection ILI", "results/evaluation/pre_protection_ili/pre_protection_ili.json", "json", "ili"),
    ("Research protector manifest", "results/protectors/research/run_manifest.json", "json", "protector"),
    ("Protected privacy evidence", "results/evaluation/final_amipo/protector_privacy_evidence.csv", "csv", "protector"),
    ("Final utility diagnostics", "results/evaluation/final_amipo/utility_diagnostics.csv", "csv", "protector"),
    ("Balanced IC CatBoost test", "results/protectors/balanced_identity_compartmentalization/balanced_ic_catboost_test.csv", "csv", "ic"),
    ("Balanced IC platform-pair comparison", "results/protectors/balanced_identity_compartmentalization/platform_pair_comparison.csv", "csv", "ic"),
    ("Balanced IC summary", "results/protectors/balanced_identity_compartmentalization/balanced_ic_summary.json", "json", "ic"),
    ("IC comparison summary", "results/protectors/identity_compartmentalization/comparison_summary.json", "json", "ic"),
]

CSS = r'''
:root{--bg:#f4f6fa;--panel:#fff;--ink:#172033;--muted:#68748a;--line:#e5e9f0;--nav:#101a2c;--blue:#365bd6;--blue2:#eaf0ff;--green:#147d55;--greenbg:#e8f7f0;--amber:#996000;--amberbg:#fff5df;--red:#b33b42;--shadow:0 8px 28px rgba(24,38,65,.06)}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}a{color:inherit;text-decoration:none}.shell{display:grid;grid-template-columns:248px minmax(0,1fr);min-height:100vh}.side{background:var(--nav);color:#dce5f5;padding:25px 16px;position:sticky;top:0;height:100vh;overflow:auto}.brand{font-size:17px;font-weight:800;letter-spacing:.02em;padding:5px 12px 24px;color:white}.brand small{display:block;color:#8ea0bc;font-size:11px;font-weight:500;margin-top:4px}.navlabel{font-size:10px;text-transform:uppercase;letter-spacing:.14em;color:#8190a9;padding:16px 12px 7px}.side a{display:block;padding:9px 12px;border-radius:8px;color:#bdc9dc;margin:2px 0;font-size:13px}.side a:hover{background:#202d43;color:white}.main{min-width:0;padding:30px clamp(18px,3vw,48px) 60px;max-width:1800px}.top{display:flex;justify-content:space-between;gap:20px;align-items:flex-start;margin-bottom:24px}.eyebrow{font-size:11px;font-weight:750;text-transform:uppercase;letter-spacing:.12em;color:var(--blue)}h1{font-size:30px;line-height:1.2;margin:5px 0 8px;letter-spacing:-.035em}.sub{color:var(--muted);max-width:820px}.pill{display:inline-flex;align-items:center;gap:7px;border-radius:30px;padding:7px 12px;font-size:12px;font-weight:750;background:var(--greenbg);color:var(--green);white-space:nowrap}.dot{width:7px;height:7px;border-radius:50%;background:currentColor}.section{margin:30px 0 14px;scroll-margin-top:18px}.section h2{font-size:20px;margin:0 0 5px;letter-spacing:-.02em}.section p{color:var(--muted);margin:0 0 15px;max-width:1000px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:13px;box-shadow:var(--shadow)}.card{padding:17px}.card .k{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.08em;font-weight:700}.card .v{font-size:24px;font-weight:800;letter-spacing:-.04em;margin:5px 0 2px;overflow-wrap:anywhere}.card .hint{color:var(--muted);font-size:12px}.panel{padding:20px;margin:14px 0}.panel h3{margin:0 0 5px;font-size:16px}.panel .desc{color:var(--muted);margin:0 0 14px;font-size:12px}.callout{padding:14px 16px;border-radius:10px;background:var(--blue2);border:1px solid #d9e3ff;margin:14px 0;color:#243a78}.callout.warn{background:var(--amberbg);border-color:#f1dfb5;color:#654400}.callout.good{background:var(--greenbg);border-color:#ccebdc;color:#145b41}.cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.tablewrap{overflow:auto;max-width:100%;border:1px solid var(--line);border-radius:9px}table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}th,td{padding:9px 11px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:#f7f9fc;color:#526078;font-size:10px;text-transform:uppercase;letter-spacing:.06em;position:sticky;top:0}tr:last-child td{border-bottom:0}td.num{text-align:right;font-variant-numeric:tabular-nums}.chart{width:100%;overflow:hidden}.chart svg{width:100%;height:auto;display:block}.legend{display:flex;flex-wrap:wrap;gap:12px;color:var(--muted);font-size:11px;margin:8px 0}.legend span:before{content:"";display:inline-block;width:8px;height:8px;border-radius:2px;background:var(--swatch);margin-right:5px}.metriclist{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px}.metric{padding:11px;background:#f7f9fc;border-radius:8px}.metric b{display:block;font-size:16px}.metric span{font-size:11px;color:var(--muted)}details{border:1px solid var(--line);border-radius:9px;margin:9px 0;background:white}summary{padding:12px 14px;cursor:pointer;font-weight:700}details .inside{padding:0 14px 14px}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:520px;overflow:auto;background:#f6f8fb;padding:13px;border-radius:8px;font-size:11px}.tag{font-size:10px;border-radius:20px;padding:3px 7px;background:#eef1f6;color:#56637a}.muted{color:var(--muted)}.small{font-size:11px}.search{width:100%;max-width:360px;border:1px solid var(--line);border-radius:8px;padding:9px 11px;font:inherit}.footer{border-top:1px solid var(--line);padding-top:18px;color:var(--muted);font-size:11px;margin-top:45px}.status{font-weight:750;color:var(--green)}.two-col{display:grid;grid-template-columns:1.3fr 1fr;gap:14px}@media(max-width:1050px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.shell{grid-template-columns:205px minmax(0,1fr)}}@media(max-width:720px){.shell{display:block}.side{height:auto;position:relative;padding:12px}.side nav{display:flex;overflow:auto;gap:4px}.side .navlabel{display:none}.side a{white-space:nowrap}.brand{padding:4px 10px 10px}.main{padding:20px 13px}.grid,.cols,.two-col{grid-template-columns:1fr}.top{display:block}.pill{margin-top:10px}h1{font-size:25px}}
'''


def esc(x: Any) -> str: return html.escape(str(x), quote=True)
def jload(p: Path):
    try: return json.loads(p.read_text(encoding='utf-8'))
    except Exception as e: return {'_dashboard_read_error':str(e)}
def num(x):
    try:
        if x is None or (isinstance(x,str) and not x.strip()): return None
        y=float(x); return y if math.isfinite(y) else None
    except (TypeError,ValueError): return None
def fmt(x, digits=4):
    if x is None: return '—'
    if isinstance(x,float): return f'{x:,.{digits}f}'.rstrip('0').rstrip('.') if math.isfinite(x) else '—'
    if isinstance(x,(dict,list)): return json.dumps(x,ensure_ascii=False)
    return str(x)
def flatten(x, prefix=''):
    out=[]
    if isinstance(x,dict):
        for k,v in x.items(): out += flatten(v, f'{prefix}.{k}' if prefix else str(k))
    elif isinstance(x,list):
        if len(x)<=80:
            for i,v in enumerate(x): out += flatten(v,f'{prefix}[{i}]')
        else: out.append((prefix,f'[{len(x)} items]'))
    else: out.append((prefix,x))
    return out
def table(headers, rows, maxrows=None):
    if not rows: return '<p class="muted">No rows available in this artifact.</p>'
    if maxrows: rows=rows[:maxrows]
    h='<div class="tablewrap"><table><thead><tr>'+''.join(f'<th>{esc(x)}</th>' for x in headers)+'</tr></thead><tbody>'
    for row in rows:
        h+='<tr>'+''.join(f'<td>{esc(fmt(v))}</td>' for v in row)+'</tr>'
    return h+'</tbody></table></div>'
def dur(sec):
    n=num(sec)
    if n is None:return '—'
    n=int(n); h,r=divmod(n,3600); m,s=divmod(r,60)
    return f'{h}h {m}m {s}s' if h else f'{m}m {s}s' if m else f'{s}s'
def svg_bar(labels, values, title, suffix='', width=900, height=None):
    vals=[num(v) or 0 for v in values]; height=height or max(180,55+len(labels)*35)
    left=205; right=width-65; top=38; bottom=height-28; plotw=right-left
    maxv=max([abs(v) for v in vals]+[1e-9]); out=[f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',f'<text x="{left}" y="20" font-size="14" font-weight="700" fill="#172033">{esc(title)}</text>']
    for i,(lab,val) in enumerate(zip(labels,vals)):
        y=top+i*max(24,(bottom-top)/max(1,len(labels)))
        bw=max(1,abs(val)/maxv*plotw)
        out += [f'<text x="{left-10}" y="{y+13}" text-anchor="end" font-size="11" fill="#526078">{esc(str(lab)[:34])}</text>',f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="18" rx="4" fill="#4968d5"/>',f'<text x="{min(right+5,left+bw+7)}" y="{y+13}" font-size="11" fill="#34415a">{esc(fmt(val,3))}{esc(suffix)}</text>']
    out.append('</svg>');return ''.join(out)
def svg_grouped(labels, series, title, width=900):
    # series = [(name, values)]
    height=max(210,90+len(labels)*48); left=210; right=width-80; top=48; plotw=right-left
    nums=[num(v) for _,vs in series for v in vs]; maxv=max([abs(v) for v in nums if v is not None]+[1e-9])
    colors=['#365bd6','#16966a','#d18a23','#8b61c2','#d15d68']; out=[f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',f'<text x="{left}" y="20" font-size="14" font-weight="700" fill="#172033">{esc(title)}</text>']
    for si,(name,_) in enumerate(series):
        out.append(f'<rect x="{left+si*145}" y="29" width="9" height="9" rx="2" fill="{colors[si%len(colors)]}"/><text x="{left+si*145+14}" y="38" font-size="10" fill="#526078">{esc(name[:20])}</text>')
    for i,lab in enumerate(labels):
        y=55+i*46;out.append(f'<text x="{left-10}" y="{y+16}" text-anchor="end" font-size="11" fill="#526078">{esc(str(lab)[:33])}</text>')
        for si,(name,vs) in enumerate(series):
            v=num(vs[i]) if i<len(vs) else None
            if v is None:continue
            bw=max(1,abs(v)/maxv*plotw); yy=y+si*8
            out.append(f'<rect x="{left}" y="{yy}" width="{bw:.1f}" height="6" rx="2" fill="{colors[si%len(colors)]}"/><text x="{min(right+4,left+bw+5)}" y="{yy+6}" font-size="9" fill="#34415a">{fmt(v,3)}</text>')
    out.append('</svg>');return ''.join(out)
def flatten_metric_rows(obj):
    terms=('accuracy','balanced_accuracy','precision','recall','f1','roc_auc','pr_auc','mrr','map','top1','rank','leakage','utility','distortion','epsilon','coverage','matched','baseline','protected')
    return [(k,v) for k,v in flatten(obj) if any(t in k.lower() for t in terms) and not isinstance(v,(dict,list))]
def read_csv(path):
    try:return pd.read_csv(path,low_memory=False)
    except Exception as e:return None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root',default='.')
    ap.add_argument('--run-id',default=DEFAULT_RUN)
    ap.add_argument('--output-dir')
    args=ap.parse_args(); root=Path(args.project_root).expanduser().resolve()
    run_dir=root/'results/pipeline_runs'/f'full_experiment_{args.run_id}'
    manifest_path=run_dir/'run_manifest.json'
    if not manifest_path.exists():raise SystemExit(f'Run manifest not found: {manifest_path}')
    manifest=jload(manifest_path)
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/'results'/f'dashboard_{args.run_id}'
    out.mkdir(parents=True,exist_ok=True)
    data={}; missing=[]; artifact_records=[]
    for name,rel,kind,group in ARTIFACTS:
        p=root/rel
        if not p.exists():missing.append((name,rel));artifact_records.append({'name':name,'path':rel,'kind':kind,'group':group,'exists':False});continue
        if kind=='json':obj=jload(p);data[name]=obj;size=p.stat().st_size
        else:df=read_csv(p);data[name]=df;size=p.stat().st_size
        artifact_records.append({'name':name,'path':rel,'kind':kind,'group':group,'exists':True,'bytes':size})

    stages=manifest.get('stages',[]); total_sec=sum(num(s.get('duration_seconds')) or 0 for s in stages)
    completed=sum(s.get('status')=='completed' for s in stages); failed=[s for s in stages if s.get('status')!='completed']
    policy=manifest.get('ic_policy_key_used','—')
    # ILI is the headline result. Preserve source columns and only infer display labels.
    ili=data.get('Final ILI comparison'); ili_rows=[]; ili_cols=[]; ili_chart=''
    if isinstance(ili,pd.DataFrame):
        ili_cols=list(ili.columns); ili_rows=ili.head(100).where(pd.notna(ili),None).values.tolist()
        metric_cols=[c for c in ili.columns if pd.api.types.is_numeric_dtype(ili[c]) and ili[c].nunique(dropna=True)>1]
        # Plot up to four numeric columns only when a categorical scenario/family column exists.
        cat=next((c for c in ili.columns if not pd.api.types.is_numeric_dtype(ili[c]) and ili[c].nunique(dropna=True)<=20),None)
        if cat and metric_cols:
            chosen=metric_cols[:4]; labels=ili[cat].astype(str).tolist()[:20]
            ili_chart=svg_grouped(labels,[(str(c),ili[c].tolist()[:20]) for c in chosen],f'ILI scenario comparison · {cat}')
    # Utility report values and ILI values remain exactly as stored.
    utility=data.get('Final utility report'); utility_pairs=flatten_metric_rows(utility) if isinstance(utility,dict) else []
    preili=data.get('Pre-protection ILI'); pre_pairs=flatten_metric_rows(preili) if isinstance(preili,dict) else []
    # Adaptive suite and baseline attacker metrics: display flattened metrics without fabricated pairing.
    attacker_json={k:v for k,v in data.items() if k in ('Phase 4 baseline attacker evaluation','Phase 8 adaptive attacker suite') and isinstance(v,dict)}
    attacker_blocks=[]
    for name,obj in attacker_json.items():
        pairs=flatten_metric_rows(obj)
        attacker_blocks.append((name,pairs,obj))
    # Build technical data panels for each selected artifact.
    artifact_panels=[]
    for name,rel,kind,group in ARTIFACTS:
        if name not in data:continue
        obj=data[name]
        if kind=='json':
            pairs=flatten_metric_rows(obj)
            summary=table(['Metric path','Recorded value'],pairs[:250]) if pairs else '<p class="muted">No recognized scalar metrics; inspect raw JSON.</p>'
            raw=esc(json.dumps(obj,indent=2,ensure_ascii=False)[:250000])
            artifact_panels.append(f'<details><summary>{esc(name)} <span class="tag">JSON</span></summary><div class="inside"><p class="small muted">{esc(rel)}</p>{summary}<details><summary>Show complete raw JSON</summary><pre>{raw}</pre></details></div></details>')
        else:
            df=obj
            if not isinstance(df,pd.DataFrame):continue
            sample=df.head(300).where(pd.notna(df),None).values.tolist()
            tab=table(list(df.columns),sample)
            stats=df.select_dtypes(include='number').describe().round(6)
            stat_html=table(['Column']+list(stats.columns),[[idx]+list(row) for idx,row in stats.iterrows()]) if len(stats.columns) else '<p class="muted">No numeric columns.</p>'
            artifact_panels.append(f'<details><summary>{esc(name)} <span class="tag">CSV · {len(df):,} rows · {len(df.columns)} columns</span></summary><div class="inside"><p class="small muted">{esc(rel)}</p><h4>Data preview</h4>{tab}<h4>Numeric descriptive statistics</h4>{stat_html}</div></details>')

    # Metadata FA-LDP per-seed chart: only plot columns that are actually present.
    ldp=data.get('Metadata FA-LDP per-seed results'); ldp_chart=''; ldp_cols=[]
    if isinstance(ldp,pd.DataFrame):
        ldp_cols=list(ldp.columns)
        eps=next((c for c in ldp.columns if 'epsilon' in c.lower()),None)
        seed=next((c for c in ldp.columns if 'seed' in c.lower()),None)
        metric=next((c for c in ldp.columns if any(t in c.lower() for t in ('leakage','roc_auc','f1')) and pd.api.types.is_numeric_dtype(ldp[c])),None)
        if eps and metric:
            grouped=ldp.groupby(eps,dropna=False)[metric].mean().reset_index()
            ldp_chart=svg_bar([str(x) for x in grouped[eps]],grouped[metric].tolist(),f'Metadata FA-LDP · mean {metric} by epsilon')
    # Duration chart.
    stage_chart=svg_bar([s.get('name','stage') for s in stages],[s.get('duration_seconds',0) for s in stages],'Pipeline execution time by stage',' sec')


    # Explicit global ILI interpretation: distinguish Phase-4 pre baseline from the
    # matched baseline used by the final Phase-8 scenario comparison.
    pre_global = num(preili.get('pre_protection_ili')) if isinstance(preili, dict) else None
    matched_baselines = []
    protected_values = []
    reductions = []
    if isinstance(ili, pd.DataFrame) and {'baseline_ili','protected_ili','absolute_reduction_points'}.issubset(ili.columns):
        matched_baselines = [num(x) for x in ili['baseline_ili'].tolist() if num(x) is not None]
        protected_values = [num(x) for x in ili['protected_ili'].tolist() if num(x) is not None]
        reductions = [num(x) for x in ili['absolute_reduction_points'].tolist() if num(x) is not None]
    matched_baseline = matched_baselines[0] if matched_baselines and max(matched_baselines)-min(matched_baselines)<1e-6 else None
    post_min = min(protected_values) if protected_values else None
    post_max = max(protected_values) if protected_values else None
    reduction_min = min(reductions) if reductions else None
    reduction_max = max(reductions) if reductions else None
    rel_min = (reduction_min/matched_baseline*100) if reduction_min is not None and matched_baseline else None
    rel_max = (reduction_max/matched_baseline*100) if reduction_max is not None and matched_baseline else None
    global_ili_cards = [
      ('Phase-4 pre-protection ILI', f'{pre_global:.2f}' if pre_global is not None else '—', 'Original baseline; Phase-4 protocol'),
      ('Final matched baseline ILI', f'{matched_baseline:.2f}' if matched_baseline is not None else '—', 'Baseline used in final Phase-8 comparisons'),
      ('Protected ILI range', f'{post_min:.2f} – {post_max:.2f}' if post_min is not None and post_max is not None else '—', f'{len(protected_values)} protected scenarios'),
      ('Reduction vs matched baseline', f'{reduction_min:.2f} – {reduction_max:.2f} pts' if reduction_min is not None and reduction_max is not None else '—', f'{rel_min:.1f}% – {rel_max:.1f}% relative' if rel_min is not None and rel_max is not None else '—')
    ]
    global_ili_card_html=''.join(f'<div class="card"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div><div class="hint">{esc(h)}</div></div>' for k,v,h in global_ili_cards)
    # Utility is intentionally multi-dimensional; the report explicitly says there is no global score.
    utility_no_global = bool(utility.get('no_global_utility_score')) if isinstance(utility,dict) else True
    utility_summary_rows=[]
    if isinstance(utility,dict):
        for row in utility.get('phase8_utility_summary',[]):
            if isinstance(row,dict):
                utility_summary_rows.append([row.get('protector'), row.get('mean_absolute_displacement_seconds'),
                    row.get('median_absolute_displacement_seconds'), row.get('p95_absolute_displacement_seconds'),
                    row.get('mean_absolute_change'), row.get('p95_absolute_change'), row.get('changed_value_fraction'),
                    row.get('finite_fraction'), row.get('zero_fraction'), row.get('dead_dimensions'), row.get('embedding_dimensions'), row.get('rows')])
    utility_summary_html=table(['Protector / configuration','Mean |Δ| seconds','Median |Δ| seconds','P95 |Δ| seconds','Mean |Δ|','P95 |Δ|','Changed fraction','Finite fraction','Zero fraction','Dead dims','Embedding dims','Rows'],utility_summary_rows)
    matp_rows=[]
    matp_profiles=utility.get('matp_v3_protector_utility',{}) if isinstance(utility,dict) else {}
    for profile, report in matp_profiles.items():
        mean=report.get('utility_mean',{}) if isinstance(report,dict) else {}
        matp_rows.append([profile,report.get('sequence_count'),report.get('event_count'),
            mean.get('gap_wasserstein_seconds'),mean.get('hour_js_divergence'),
            mean.get('weekday_js_divergence'),mean.get('duration_ratio'),
            report.get('timestamp_order_violations'),report.get('max_spatial_feature_delta')])
    matp_utility_html=table(['MATP-v3 profile','Sequences','Events','Gap Wasserstein (s)','Hour JS divergence','Weekday JS divergence','Duration ratio','Timestamp order violations','Max spatial delta'],matp_rows)
    global_ili_explanation = (
      'The Phase-4 pre-protection ILI and the final Phase-8 matched baseline are different reported baselines. '
      'The pre-protection report explicitly warns that the final matched comparative ILI may use a different baseline '
      'because some families use Phase-8 adaptive or MATP-v3 paired protocols. Therefore, this dashboard does NOT '
      'subtract the Phase-4 value from the final protected values or present that as a valid global pre/post reduction. '
      'The defensible scenario reductions shown here are relative to the matched baseline inside the final ILI CSV.'
    )
    # Accessible narrative: explain concepts without declaring a positive result unless data explicitly supports it.
    ili_status='ILI output found' if isinstance(ili,pd.DataFrame) else 'Final ILI output missing'
    ili_explain=('The table below is the final scenario-level ILI output. Compare the baseline and protected rows using the exact columns in the report. '
                 'Lower leakage / lower attacker success generally indicates stronger privacy, while utility metrics must be read separately. '
                 'Do not treat an ILI change as proof that every individual attacker was defeated.')
    warnings=[
      'The run manifest records successful execution; it does not independently validate experimental design, statistical assumptions, or reproducibility.',
      'The final ILI evidence has previously been described as partially matched. Check the status/coverage fields in the ILI report before claiming a fully matched comparison.',
      'LINKSOCIAL ranking uses three candidates per query. It must not be described as unrestricted large-gallery retrieval.',
      'FA-LDP epsilon values in this project are feature-level composed values; do not claim certified user-level differential privacy without a separate formal accounting proof.',
      'A CSV row is not automatically a separate independent trial. Use the report definitions to interpret seeds, splits, and aggregation.'
    ]
    if failed:warnings.insert(0,'At least one stage is not marked completed in the selected manifest.')
    # Dashboard overview cards.
    run_status=str(manifest.get('status','unknown')).upper()
    status_class='good' if run_status=='COMPLETED' and not failed else 'warn'
    cards=[('Pipeline status',run_status,'Execution state from run manifest'),('Stages completed',f'{completed}/{len(stages)}','Stages marked completed'),('Recorded runtime',dur(total_sec),'Sum of stage durations'),('IC policy key',policy,'Selected policy recorded by the runner')]
    card_html=''.join(f'<div class="card"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div><div class="hint">{esc(h)}</div></div>' for k,v,h in cards)
    # Headline ILI view and utility metric view.
    ili_table=table(ili_cols,ili_rows) if ili_cols else '<div class="callout warn">Final ILI CSV was not found or could not be read. The dashboard cannot calculate or display headline ILI values.</div>'
    utility_table=table(['Metric path','Recorded value'],utility_pairs[:100]) if utility_pairs else '<p class="muted">No final utility report metrics could be extracted. Inspect the raw report below.</p>'
    pre_table=table(['Metric path','Recorded value'],pre_pairs[:100]) if pre_pairs else '<p class="muted">No pre-protection ILI scalar metrics were detected.</p>'
    attacker_html=''
    for name,pairs,obj in attacker_blocks:
        attacker_html+=f'<div class="panel"><h3>{esc(name)}</h3><p class="desc">Metrics extracted from the stored report. Paths are retained to show their original nesting.</p>{table(["Metric path","Value"],pairs[:180]) if pairs else "<p class=muted>No common metric names detected; inspect raw JSON.</p>"}<details><summary>Raw report</summary><pre>{esc(json.dumps(obj,indent=2,ensure_ascii=False)[:250000])}</pre></details></div>'
    # Protector results include adaptive, temporal, privacy evidence and utility diagnostics.
    protector_names=['Metadata FA-LDP adaptive summary','Metadata FA-LDP per-seed results','MATP-v3 aggregate metrics','MATP-v3 profile comparison','Protected privacy evidence','Final utility diagnostics','Research protector manifest']
    protector_summary=''.join(f'<p><b>{esc(n)}:</b> '+(f'{len(data[n])} rows, {len(data[n].columns)} columns' if isinstance(data.get(n),pd.DataFrame) else 'JSON report available' if n in data else 'not found')+'</p>' for n in protector_names)
    stage_rows=[[i+1,s.get('name'),s.get('status'),dur(s.get('duration_seconds')),s.get('resumed',False)] for i,s in enumerate(stages)]
    stage_table=table(['#','Pipeline stage','Status','Duration','Resumed'],stage_rows)
    # Artifact availability table.
    avail=table(['Research artifact','Type','Availability','Project-relative path'],[[r['name'],r['kind'].upper(),'Available' if r['exists'] else 'Missing',r['path']] for r in artifact_records])
    # Search/filter technical artifact details in browser.
    doc=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AMIPO Research Dashboard · {esc(args.run_id)}</title><style>{CSS}</style></head><body><div class="shell"><aside class="side"><div class="brand">AMIPO <small>Research results dashboard</small></div><nav><div class="navlabel">Research results</div><a href="#overview">Overview</a><a href="#global">Global outcomes</a><a href="#ili">Final ILI results</a><a href="#attackers">Attacker evaluation</a><a href="#protectors">Protectors & utility</a><a href="#ic">Identity compartmentalization</a><div class="navlabel">Execution & evidence</div><a href="#pipeline">Pipeline execution</a><a href="#artifacts">All source artifacts</a><a href="#caveats">Interpretation notes</a></nav></aside><main class="main"><div class="top"><div><div class="eyebrow">AMIPO · Full experiment · Research evidence</div><h1>Privacy protection results</h1><div class="sub">A guided view of what the pipeline measured, what changed after protection, and where to inspect the underlying evidence. Run <b>{esc(args.run_id)}</b> · generated {esc(datetime.now().astimezone().isoformat(timespec='seconds'))}.</div></div><div class="pill"><span class="dot"></span>{esc(run_status)} · {completed}/{len(stages)} stages</div></div>
<section id="overview" class="section"><h2>At a glance</h2><p>Start here for the experiment's execution state and the main result files. The numerical conclusions below are taken from the saved artifacts, with protocol compatibility called out explicitly.</p><div class="grid">{card_html}</div><div class="callout"><b>How to read this dashboard.</b> Attacker performance is evidence of identity leakage: higher attacker success generally means more privacy leakage. Protection should reduce leakage while retaining useful data functionality. These are two different outcomes and should be evaluated together.</div></section>
<section id="global" class="section"><h2>Global research outcomes</h2><p>These are the headline numbers. The first two ILI values come from different evaluation protocols, so they are displayed separately rather than combined into a misleading pre/post percentage.</p><div class="grid">{global_ili_card_html}</div><div class="callout warn"><b>Important comparability note.</b> {esc(global_ili_explanation)}</div><div class="panel"><h3>Global utility — multi-dimensional, not one score</h3><p class="desc">The final utility report explicitly records <b>no_global_utility_score = {str(utility_no_global).lower()}</b>. AMIPO's utility evidence is therefore shown as separate measured dimensions, not collapsed into an invented scalar.</p><p>Read utility alongside privacy: temporal distortion, metadata feature changes, behavioural feature changes, cross-platform feature displacement, and multimodal embedding diagnostics describe different kinds of utility cost.</p><h4>Phase-8 utility diagnostics</h4>{utility_summary_html}<h4>MATP-v3 temporal utility by profile</h4>{matp_utility_html}<div class="callout">A duration ratio near 1 indicates that aggregate sequence duration is preserved. Gap Wasserstein distance and Jensen–Shannon divergences measure distribution changes; smaller values generally indicate closer distributions, but they are not interchangeable or a universal utility score.</div></div></section>
<section id="ili" class="section"><h2>1 · Final attacker ILI — headline comparison</h2><p><b>What this means:</b> the Identity Leakage Index (ILI) consolidates attacker-family evidence into a common summary. This section displays the final scenario comparison exactly as saved by the pipeline. Its baseline is the Phase-8 matched baseline (74.3491), not the Phase-4 pre-protection ILI (68.4033). Use the metric definitions and evidence-status fields in the source output when interpreting it.</p><div class="panel"><h3>Final ILI scenario comparison</h3><p class="desc">Source: results/evaluation/phase8/ili_full_matp_v3/ili_scenario_comparison.csv · {ili_status}</p>{ili_chart if ili_chart else ''}{ili_table}<div class="callout warn">Interpretation: lower ILI / leakage is generally desirable, but only compare scenarios with compatible evidence and coverage. A partial-match status must remain visible in any paper or presentation.</div></div><div class="cols"><div class="panel"><h3>Before protection</h3><p class="desc">Pre-protection ILI report</p>{pre_table}</div><div class="panel"><h3>Final utility report</h3><p class="desc">The pipeline's final utility components; no single global utility score is assumed.</p>{utility_table}</div></div></section>
<section id="attackers" class="section"><h2>2 · Attacker evaluation</h2><p><b>Surface-level explanation:</b> an attacker is a model or method attempting to infer identity or link records. Accuracy, F1, ROC-AUC, MRR and top-1 measure different aspects; they are not interchangeable. Compare like-for-like tasks, datasets, splits and attacker protocols.</p>{attacker_html or '<div class="callout warn">Baseline/adaptive attacker JSON reports were not available.</div>'}</section>
<section id="protectors" class="section"><h2>3 · Protector results and utility</h2><p>Each protector changes a different signal. The reports below expose the measured privacy and utility evidence; do not assume that a protector improves every attacker family or every utility dimension.</p><div class="panel"><h3>Protector evidence inventory</h3>{protector_summary}</div>{ldp_chart and f'<div class="panel"><h3>Metadata FA-LDP epsilon trend</h3><p class="desc">Mean of the detected numeric metric grouped by epsilon. The metric and values are read from the per-seed CSV.</p><div class="chart">{ldp_chart}</div></div>' or ''}<div class="callout warn">FA-LDP interpretation: epsilon is a privacy parameter only under the mechanism's stated assumptions and accounting. The project records feature-level composition; this dashboard does not certify user-level differential privacy.</div></section>
<section id="ic" class="section"><h2>4 · Identity compartmentalization</h2><p>This section contains the balanced-IC finalist and platform-pair evidence. The selected policy key recorded for the completed full run is <b>{esc(policy)}</b>. The balanced IC experiment's control selection and candidate results are supporting evidence, not a replacement for the full-run manifest.</p>{''.join(artifact_panels[[i for i,(n,*_) in enumerate(ARTIFACTS) if n in ('Balanced IC CatBoost test','Balanced IC platform-pair comparison','Balanced IC summary','IC comparison summary')][0]:]) if False else ''}<div class="panel"><h3>IC evidence files</h3>{''.join(next((x for x in artifact_panels if f'<summary>{esc(n)} ' in x), '') for n in ('Balanced IC CatBoost test','Balanced IC platform-pair comparison','Balanced IC summary','IC comparison summary'))}</div></section>
<section id="pipeline" class="section"><h2>5 · How the pipeline ran</h2><p>This is the execution trace, not the research conclusion. Durations come from the run manifest. Expand individual stages in the technical evidence section to inspect recorded details.</p><div class="panel"><div class="chart">{stage_chart}</div>{stage_table}</div></section>
<section id="artifacts" class="section"><h2>6 · Technical evidence and source artifacts</h2><p>For a researcher or reviewer: exact paths, table columns, descriptive statistics, extracted JSON metrics and raw reports. Search the artifact list by filename or metric name.</p>{avail}<input id="artifactSearch" class="search" type="search" placeholder="Filter technical evidence…" oninput="filterArtifacts()"><div id="artifactDetails">{''.join(artifact_panels)}</div></section>
<section id="caveats" class="section"><h2>7 · Interpretation and limitations</h2><div class="callout warn"><b>Research safeguards</b><ul>{''.join(f'<li>{esc(w)}</li>' for w in warnings)}</ul></div><p class="muted small">The dashboard intentionally does not invent absent values, silently reconcile incompatible experiments, or label a protector successful merely because its stage completed.</p></section><div class="footer">Generated locally from existing AMIPO results · Read-only · No training or experiment stages executed · {esc(args.run_id)}</div></main></div><script>function filterArtifacts(){{const q=document.getElementById('artifactSearch').value.toLowerCase();document.querySelectorAll('#artifactDetails details').forEach(d=>{{d.style.display=d.innerText.toLowerCase().includes(q)?'':'none';}});}}</script></body></html>'''
    (out/'index.html').write_text(doc,encoding='utf-8')
    inventory={'run_id':args.run_id,'manifest_status':manifest.get('status'),'stages':stages,'artifacts':artifact_records,'warnings':warnings,'generated_at':datetime.now().astimezone().isoformat()}
    (out/'dashboard_inventory.json').write_text(json.dumps(inventory,indent=2,ensure_ascii=False),encoding='utf-8')
    # Terminal report: all headline findings and evidence availability.
    print('\n'+'='*78+'\nAMIPO RESEARCH DASHBOARD — FINAL RESULTS\n'+'='*78)
    print(f"Run: {args.run_id} | Status: {run_status} | Stages: {completed}/{len(stages)} | Runtime: {dur(total_sec)}")
    print(f"Selected IC policy: {policy}")
    print('\nGLOBAL ILI CONTEXT')
    print(f'  Phase-4 pre-protection ILI: {fmt(pre_global, 4)}')
    print(f'  Final Phase-8 matched baseline ILI: {fmt(matched_baseline, 4)}')
    print(f'  Protected ILI range: {fmt(post_min, 4)} to {fmt(post_max, 4)}')
    print(f'  Reduction vs matched baseline: {fmt(reduction_min, 4)} to {fmt(reduction_max, 4)} ILI points')
    print(f'  Relative reduction vs matched baseline: {fmt(rel_min, 2)}% to {fmt(rel_max, 2)}%')
    print('  CAUTION: Phase-4 pre-protection ILI and Phase-8 matched baseline use different evidence protocols.')
    print('\nGLOBAL UTILITY')
    print('  No single global utility score is defined; inspect multi-dimensional protector utility tables in dashboard.')
    print('\nFINAL ILI COMPARISON')
    if isinstance(ili,pd.DataFrame): print(ili.to_string(index=False,max_rows=100,max_cols=40))
    else: print('MISSING')
    print('\nFINAL UTILITY REPORT')
    for k,v in utility_pairs:print(f'  {k}: {fmt(v)}')
    print('\nATTACKER REPORT METRICS')
    for name,pairs,obj in attacker_blocks:
        print(f'\n{name}')
        for k,v in pairs[:180]:print(f'  {k}: {fmt(v)}')
    print('\nARTIFACT AVAILABILITY')
    for r in artifact_records:print(f"  {'OK  ' if r['exists'] else 'MISS'} {r['name']}: {r['path']}")
    print('\nPIPELINE STAGES')
    for i,s in enumerate(stages,1):print(f"  {i:02d}. {s.get('status','?'):10} {dur(s.get('duration_seconds')):>12}  {s.get('name','')}")
    print('\nINTERPRETATION NOTES')
    for w in warnings:print('  - '+w)
    print(f'\nDashboard: {out / "index.html"}')
    print(f'Inventory: {out / "dashboard_inventory.json"}')
    print('No source results were modified.')

if __name__=='__main__':main()
