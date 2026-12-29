#!/usr/bin/env python3
"""Evaluate all temporal arms with paired GBM summary ablations and adaptive Siamese-GRU."""
from __future__ import annotations

import sys
import argparse
import json
import random
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from torch import nn
from torch.utils.data import DataLoader
from temporal_common import ROOT, BASELINE, NEW_ROOT, EVAL_ROOT, SEEDS, load_frame, sequences_from_frame, pair_index, metrics, write_json
from attackers.temporal.attacker import SiameseGRU, PairSequenceDataset, collate_sequences

ARM_FILES={
 'grid_6h':NEW_ROOT/'grid_6h'/'xsitetraj_grid_features.parquet',
 'gap_reorder':NEW_ROOT/'gap_reorder'/'xsitetraj_gap_reorder_features.parquet',
 'adversarial':NEW_ROOT/'adversarial'/'xsitetraj_adversarial_features.parquet',
 'gap_order_shuffle':NEW_ROOT/'diagnostics'/'gap_order_shuffle.parquet',
 'hour_weekday_shuffle_diagnostic':NEW_ROOT/'diagnostics'/'hour_weekday_shuffle_diagnostic.parquet',
}
FAMILIES={'spatial':[0,1,7],'gap_only':[6],'hour_weekday':[2,3,4,5],
          'temporal_no_spatial':[2,3,4,5,6],'full':[0,1,2,3,4,5,6,7]}


def seq_summary(seqs, cols):
    result=[]
    for x in seqs:
        z=x[:,cols]; stats=[]
        for fn in (np.mean,np.std): stats.extend(np.asarray(fn(z,axis=0)).ravel().tolist())
        for q in (.1,.5,.9): stats.extend(np.quantile(z,q,axis=0).ravel().tolist())
        stats.append(float(len(x))); result.append(stats)
    return np.asarray(result,dtype=np.float32)


def pair_matrix(summary,pairs):
    A=np.asarray([summary[a] for a,b,y in pairs]); B=np.asarray([summary[b] for a,b,y in pairs])
    return np.concatenate([np.abs(A-B),A*B],axis=1),np.asarray([y for a,b,y in pairs],dtype=int)


def gbm_eval(seqs,pairs,seed):
    rows=[]
    for family,cols in FAMILIES.items():
        sm=seq_summary(seqs,cols); Xtr,ytr=pair_matrix(sm,pairs['train']); Xva,yva=pair_matrix(sm,pairs['validation']); Xte,yte=pair_matrix(sm,pairs['test'])
        model=HistGradientBoostingClassifier(max_iter=180,learning_rate=.08,max_leaf_nodes=15,l2_regularization=1.0,random_state=seed)
        model.fit(Xtr,ytr); sv=model.predict_proba(Xte)[:,1]
        rows.append({'attacker':'hist_gradient_boosting_summary','family':family,'seed':seed,**metrics(yte,sv)})
    return rows


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def gru_eval(seqs,pairs,seed,epochs,batch_size,lr,device):
    seed_everything(seed); model=SiameseGRU(input_size=8,hidden=48).to(device); opt=torch.optim.Adam(model.parameters(),lr=lr); lossfn=nn.BCEWithLogitsLoss()
    train=DataLoader(PairSequenceDataset(seqs,pairs['train']),batch_size=batch_size,shuffle=True,collate_fn=collate_sequences,generator=torch.Generator().manual_seed(seed))
    val=DataLoader(PairSequenceDataset(seqs,pairs['validation']),batch_size=batch_size,shuffle=False,collate_fn=collate_sequences)
    best=float('inf'); state=None
    for ep in range(epochs):
        model.train()
        for aa,la,bb,lb,y in train:
            aa,la,bb,lb,y=aa.to(device),la.to(device),bb.to(device),lb.to(device),y.to(device)
            opt.zero_grad(); loss=lossfn(model(aa,la,bb,lb),y); loss.backward(); opt.step()
        model.eval(); vals=[]
        with torch.no_grad():
            for aa,la,bb,lb,y in val:
                vals.append(float(lossfn(model(aa.to(device),la.to(device),bb.to(device),lb.to(device)),y.to(device))))
        v=float(np.mean(vals)) if vals else float('inf')
        if v<best: best=v; state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
    if state is not None: model.load_state_dict(state)
    test=DataLoader(PairSequenceDataset(seqs,pairs['test']),batch_size=batch_size,shuffle=False,collate_fn=collate_sequences); ys=[]; scores=[]
    model.eval()
    with torch.no_grad():
        for aa,la,bb,lb,y in test:
            scores.extend(torch.sigmoid(model(aa.to(device),la.to(device),bb.to(device),lb.to(device))).cpu().numpy().tolist()); ys.extend(y.numpy().tolist())
    return {'attacker':'siamese_gru_adaptive','seed':seed,'best_validation_loss':best,**metrics(ys,scores)}


def validate_alignment(base,other,path):
    if len(base)!=len(other): raise ValueError(f'{path}: row count mismatch')
    for c in ('unified_user_id','platform','split','sequence_length'):
        if c in base and c in other and not base[c].reset_index(drop=True).equals(other[c].reset_index(drop=True)): raise ValueError(f'{path}: {c} alignment mismatch')
    if 'record_ids' in base and 'record_ids' in other:
        for i,(x,y) in enumerate(zip(base.record_ids,other.record_ids)):
            if list(x)!=list(y): raise ValueError(f'{path}: record id mismatch row {i}')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--baseline',type=Path,default=BASELINE); p.add_argument('--output',type=Path,default=EVAL_ROOT); p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS)); p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--include-matp-v3',action='store_true'); p.add_argument('--skip-gbm',action='store_true'); p.add_argument('--skip-gru',action='store_true'); p.add_argument('--arms',nargs='*',default=['grid_6h','gap_reorder','adversarial','gap_order_shuffle','hour_weekday_shuffle_diagnostic']); a=p.parse_args()
    base=load_frame(a.baseline); arms={'baseline':(base,sequences_from_frame(base))}
    for name in a.arms:
        if name not in ARM_FILES: raise ValueError(f'Unknown arm {name}; choices={list(ARM_FILES)}')
        path=ARM_FILES[name]
        if not path.exists(): print(f'[skip] missing arm {name}: {path}'); continue
        fr=load_frame(path); validate_alignment(base,fr,path); arms[name]=(fr,sequences_from_frame(fr))
    if a.include_matp_v3:
        for prof in ('mild','moderate','strong'):
            path=ROOT/'results/protectors/research/temporal/matp_v3'/prof/'xsitetraj_matp_features.parquet'
            if path.exists():
                fr=load_frame(path); validate_alignment(base,fr,path); arms['matp_v3_'+prof]=(fr,sequences_from_frame(fr))
    a.output.mkdir(parents=True,exist_ok=True); gbm_rows=[]; gru_rows=[]; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for seed in a.seeds:
        pairs=pair_index(base,seed); print(f'\nSEED {seed} pairs={{k:len(v) for k,v in pairs.items()}}',flush=True)
        for name,(fr,seqs) in arms.items():
            print(f'[{seed}] {name}: GBM/GRU',flush=True)
            if not a.skip_gbm:
                for r in gbm_eval(seqs,pairs,seed): gbm_rows.append({'arm':name,**r})
            if not a.skip_gru:
                r=gru_eval(seqs,pairs,seed,a.epochs,a.batch_size,a.lr,device); gru_rows.append({'arm':name,**r}); print(' GRU test',r,flush=True)
    if gbm_rows:
        pd.DataFrame(gbm_rows).to_csv(a.output/'gbm_ablation_per_seed.csv',index=False)
    if gru_rows:
        pd.DataFrame(gru_rows).to_csv(a.output/'gru_per_seed.csv',index=False)
    for fname,rows in [('gbm_ablation_per_seed.csv',gbm_rows),('gru_per_seed.csv',gru_rows)]:
        if rows:
            df=pd.DataFrame(rows); metrics_cols=[c for c in ('accuracy','balanced_accuracy','f1','roc_auc','average_precision') if c in df]
            group_cols=['arm']+(['family'] if 'family' in df else [])
            agg=df.groupby(group_cols)[metrics_cols].agg(['mean','std']).reset_index(); agg.to_csv(a.output/fname.replace('_per_seed','_aggregate'),index=False)
    write_json({'arms':list(arms),'seeds':a.seeds,'epochs':a.epochs,'batch_size':a.batch_size,'device':str(device),'notes':['All arms use same deterministic pair indices per seed.','GRU is independently retrained on each arm (adaptive evaluation).','GBM is a summary-statistics attacker, not equivalent to GRU.','No transformer attacker is included in this first toolkit version.']},a.output/'evaluation_manifest.json')
    print('Evaluation complete:',a.output)
if __name__=='__main__':main()
