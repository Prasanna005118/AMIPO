#!/usr/bin/env python3
"""Generate all candidate temporal arms, run E0/E2/E4, then evaluate all arms."""
import argparse, subprocess, sys
from pathlib import Path
from temporal_common import ROOT


def run(script,*args):
    cmd=[sys.executable,str(ROOT/'scripts'/script),*map(str,args)]
    print('\n>>>',' '.join(cmd),flush=True); subprocess.run(cmd,cwd=ROOT,check=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,nargs='+',default=[42,123,2026,7,99]); p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--grid-hours',type=float,default=6.0); p.add_argument('--skip-adversarial',action='store_true'); p.add_argument('--include-matp-v3',action='store_true'); p.add_argument('--skip-gbm',action='store_true'); p.add_argument('--skip-gru',action='store_true'); a=p.parse_args()
    run('audit_temporal_protection.py')
    run('protect_temporal_grid.py','--grid-hours',a.grid_hours)
    run('protect_temporal_gap_reorder.py','--seed',a.seeds[0])
    run('shuffle_temporal_diagnostics.py','--seed',a.seeds[0])
    if not a.skip_adversarial:
        run('train_adversarial_temporal.py','--epochs',max(2,min(8,a.epochs)),'--seed',a.seeds[0],'--batch-size',a.batch_size)
    run('audit_cross_platform_cadence.py')
    ev=['--seeds',*a.seeds,'--epochs',a.epochs,'--batch-size',a.batch_size]
    if a.include_matp_v3: ev.append('--include-matp-v3')
    if a.skip_gbm: ev.append('--skip-gbm')
    if a.skip_gru: ev.append('--skip-gru')
    if a.skip_adversarial: ev += ['--arms','grid_6h','gap_reorder','gap_order_shuffle','hour_weekday_shuffle_diagnostic']
    run('evaluate_temporal_all.py',*ev)
    print('\nALL TEMPORAL EXPERIMENTS FINISHED')
if __name__=='__main__':main()
