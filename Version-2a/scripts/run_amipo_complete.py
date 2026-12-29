#!/usr/bin/env python3
"""AMIPO Version-2a: end-to-end consolidation of already-completed experiments.

This runner intentionally reuses existing attacker/protector/evaluation artifacts.
It does NOT train attackers, regenerate protectors, or rerun adaptive attacker
experiments. It refreshes diagnostics, computes the configured six-family ILI,
and creates consolidated final reports.

Run from project root:
    python scripts/run_amipo_complete.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root', type=Path, default=Path('.'))
    ap.add_argument('--temporal-query-csv', default='results/evaluation/phase8/temporal_paired_full/temporal_paired_query_results.csv')
    ap.add_argument('--ili-output-dir', default='results/evaluation/phase8/ili_full_custom_min')
    ap.add_argument('--skip-diagnostics', action='store_true', help='Reuse existing Phase 8 utility diagnostics without refreshing them.')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    root = args.project_root.resolve()
    scripts = {
        'diagnostics': root / 'scripts/run_phase8_evaluation.py',
        'phase8_finalizer': root / 'scripts/finalize_phase8.py',
        'ili_calculator': root / 'scripts/calculate_full_ili.py',
        'final_report': root / 'scripts/finalize_amipo_results.py',
    }
    required = [
        'results/evaluation/phase4/attacker_evaluation.json',
        'results/evaluation/phase8/attackers/phase8_adaptive_attacker_suite.json',
        'results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv',
        args.temporal_query_csv,
        'results/evaluation/phase8/attackers/behavioural/behavioural_original_test_predictions.parquet',
        'results/evaluation/phase8/attackers/behavioural/behavioural_protected_test_predictions.parquet',
        'results/evaluation/phase8/attackers/multimodal/multimodal_original_test_predictions.parquet',
        'results/evaluation/phase8/attackers/multimodal/multimodal_protected_test_predictions.parquet',
        'experiments/configs/ili_methodology.json',
    ]
    missing = [p for p in required if not (root / p).is_file()]
    missing_scripts = [str(p.relative_to(root)) for p in scripts.values() if not p.is_file()]
    if missing or missing_scripts:
        print('AMIPO preflight FAILED. No stage was executed.')
        if missing:
            print('\nMissing required existing evaluation artifacts:')
            for p in missing: print('  -', p)
        if missing_scripts:
            print('\nMissing scripts:')
            for p in missing_scripts: print('  -', p)
        return 2

    stages = []
    if not args.skip_diagnostics:
        stages.append(('phase8_diagnostics', [sys.executable, str(scripts['diagnostics']), '--project-root', str(root)]))
    stages.extend([
        ('full_six_family_ili', [sys.executable, str(scripts['ili_calculator']), '--project-root', str(root), '--temporal-query-csv', args.temporal_query_csv, '--output-dir', args.ili_output_dir]),
        ('phase8_evidence_report', [sys.executable, str(scripts['phase8_finalizer']), '--project-root', str(root), '--ili-root', args.ili_output_dir]),
        ('final_amipo_report', [sys.executable, str(scripts['final_report']), '--project-root', str(root), '--ili-root', args.ili_output_dir]),
    ])

    run_id = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = root / 'results/pipeline_runs/full_existing_results' / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        'project': 'AMIPO Version-2a',
        'run_id': run_id,
        'mode': 'reuse_existing_evaluations',
        'started_at': dt.datetime.now().astimezone().isoformat(),
        'project_root': str(root),
        'attacker_training': False,
        'protector_generation': False,
        'adaptive_attacker_training': False,
        'stages': [],
    }
    (run_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('AMIPO complete results pipeline')
    print('Mode: reuse existing evaluations; no attacker/protector training or reruns')
    print('Project:', root)
    print('Run manifest:', run_dir / 'run_manifest.json')

    failures = 0
    log_path = run_dir / 'pipeline.log'
    for name, command in stages:
        rel_cmd = [str(Path(x).relative_to(root)) if x.startswith(str(root) + '/') else x for x in command]
        print('\n[PLAN]' if args.dry_run else '\n[RUN]', name, flush=True)
        print(' '.join(command), flush=True)
        if args.dry_run:
            manifest['stages'].append({'id': name, 'status': 'planned', 'command': rel_cmd})
            continue
        started = time.perf_counter()
        proc = subprocess.run(command, cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        duration = round(time.perf_counter() - started, 3)
        with log_path.open('a', encoding='utf-8') as f:
            f.write(f'\n===== {name} (rc={proc.returncode}) =====\n{proc.stdout}\n')
        print(proc.stdout, end='' if proc.stdout.endswith('\n') else '\n')
        ok = proc.returncode == 0
        manifest['stages'].append({'id': name, 'status': 'success' if ok else 'failed', 'return_code': proc.returncode, 'duration_seconds': duration, 'command': rel_cmd})
        if not ok:
            failures += 1
            print(f'[FAILED] {name}; stopping to avoid producing a misleading final report.')
            break

    manifest['finished_at'] = dt.datetime.now().astimezone().isoformat()
    manifest['status'] = 'planned' if args.dry_run else ('success' if failures == 0 else 'failed')
    (run_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    if not args.dry_run and failures == 0:
        print('\nAMIPO results pipeline completed.')
        print('Final report: results/evaluation/final_amipo/FINAL_AMIPO_RESULTS.md')
        print('Final JSON:   results/evaluation/final_amipo/final_amipo_results.json')
        print('ILI output:   ' + args.ili_output_dir)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
