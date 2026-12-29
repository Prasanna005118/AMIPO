#!/usr/bin/env python3
"""Design C: learned bounded gap warp trained adversarially against SiameseGRU.

This is a research prototype. It learns a shared per-event gap multiplier and
reconstructs coherent timestamps/features for the exported protected parquet.
"""
from __future__ import annotations
import argparse, copy
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader
from temporal_common import BASELINE, NEW_ROOT, load_frame, parse_ts, pair_index, write_json
from attackers.temporal.attacker import SiameseGRU, PairSequenceDataset, collate_sequences

class GapWarp(nn.Module):
    def __init__(self, max_log_multiplier=float(np.log(2.0))):
        super().__init__(); self.net=nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1)); self.bound=float(max_log_multiplier)
    def forward(self,x):
        delta=self.bound*torch.tanh(self.net(x).squeeze(-1))
        return delta


class TemporalPairDataset(torch.utils.data.Dataset):
    def __init__(self, frame, sequences, pairs):
        self.sequences=sequences; self.pairs=pairs
        self.epoch_seconds=[]
        for row in frame.itertuples(index=False):
            self.epoch_seconds.append(parse_ts(row.timestamps).asi8.astype(np.float64)/1e9)
    def __len__(self): return len(self.pairs)
    def __getitem__(self,i):
        ia,ib,y=self.pairs[i]
        return self.sequences[ia],self.epoch_seconds[ia],self.sequences[ib],self.epoch_seconds[ib],y


def collate_temporal(batch):
    max_len=min(128,max(max(len(z[0]),len(z[2])) for z in batch)); feat=batch[0][0].shape[1]
    xa=np.zeros((len(batch),max_len,feat),np.float32); xb=np.zeros_like(xa)
    ta=np.zeros((len(batch),max_len),np.float64); tb=np.zeros_like(ta); la=[]; lb=[]; yy=[]
    for i,(a,at,b,bt,y) in enumerate(batch):
        a=a[:max_len]; at=at[:max_len]; b=b[:max_len]; bt=bt[:max_len]
        xa[i,:len(a)]=a; ta[i,:len(at)]=at; xb[i,:len(b)]=b; tb[i,:len(bt)]=bt
        la.append(len(a)); lb.append(len(b)); yy.append(y)
    return torch.tensor(xa),torch.tensor(ta,dtype=torch.float64),torch.tensor(la),torch.tensor(xb),torch.tensor(tb,dtype=torch.float64),torch.tensor(lb),torch.tensor(yy,dtype=torch.float32)


def transform_one(x, absolute_ts, lengths, generator):
    device=x.device; B,T,_=x.shape
    mask=torch.arange(T,device=device)[None,:] < lengths.to(device)[:,None]
    delta=generator(x)*mask
    gaps=torch.expm1(torch.clamp(x[:,:,6].to(torch.float64),min=0.0))*torch.exp(delta.to(torch.float64))
    gaps[:,0]=0.0
    base=absolute_ts[:,0].to(device=device,dtype=torch.float64)
    new_ts=base[:,None]+torch.cumsum(gaps,dim=1)
    day=torch.floor(new_ts/86400.0)
    hour=torch.remainder(new_ts,86400.0)/3600.0
    weekday=torch.remainder(day+3.0,7.0)
    out=x.clone()
    out[:,:,2]=torch.sin(2.0*torch.pi*hour/24.0).to(x.dtype)
    out[:,:,3]=torch.cos(2.0*torch.pi*hour/24.0).to(x.dtype)
    out[:,:,4]=torch.sin(2.0*torch.pi*weekday/7.0).to(x.dtype)
    out[:,:,5]=torch.cos(2.0*torch.pi*weekday/7.0).to(x.dtype)
    out[:,:,6]=torch.log1p(gaps).to(x.dtype)
    out=out*mask.unsqueeze(-1)
    return out,delta,mask,gaps


def transform_batch(batch, generator, device):
    xa,ta,la,xb,tb,lb,y=batch
    xa,xb=xa.to(device),xb.to(device)
    aa,da,ma,ga=transform_one(xa,ta,la,generator)
    bb,db,mb,gb=transform_one(xb,tb,lb,generator)
    return aa,la.to(device),bb,lb.to(device),da,db,ma,mb,ga,gb,y.to(device)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--baseline',type=Path,default=BASELINE); p.add_argument('--output',type=Path,default=NEW_ROOT/'adversarial'/'xsitetraj_adversarial_features.parquet'); p.add_argument('--epochs',type=int,default=6); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--seed',type=int,default=42); p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--utility-weight',type=float,default=2.0); p.add_argument('--max-multiplier',type=float,default=2.0); a=p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    frame=load_frame(a.baseline); seqs=[np.stack([np.asarray(z,dtype=np.float32) for z in row.features]) for row in frame.itertuples(index=False)]
    pairs=pair_index(frame,a.seed); ds=TemporalPairDataset(frame,seqs,pairs['train']); loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,collate_fn=collate_temporal)
    attacker=SiameseGRU(input_size=8,hidden=48).to(device); generator=GapWarp(np.log(a.max_multiplier)).to(device)
    opt_a=torch.optim.Adam(attacker.parameters(),lr=a.lr); opt_g=torch.optim.Adam(generator.parameters(),lr=a.lr*.5); bce=nn.BCEWithLogitsLoss(); history=[]
    for epoch in range(a.epochs):
        attacker.train(); generator.train(); losses_a=[]; losses_g=[]
        for batch in loader:
            # Attacker update on current transformed representation.
            aa,la_len,bb,lb_len,da,db,ma,mb,ga,gb,y=transform_batch(batch,generator,device)
            opt_a.zero_grad(); logits=attacker(aa,la_len,bb,lb_len); la=bce(logits,y); la.backward(); opt_a.step(); losses_a.append(float(la.detach()))
            # Protector update: freeze attacker, maximize its linkage loss while penalizing distortion.
            for q in attacker.parameters(): q.requires_grad_(False)
            opt_g.zero_grad(); aa,la_len,bb,lb_len,da,db,ma,mb,ga,gb,y=transform_batch(batch,generator,device)
            logits=attacker(aa,la_len,bb,lb_len); attack_loss=bce(logits,y)
            utility=((da.square()*ma).sum()/(ma.sum()+1e-8)+(db.square()*mb).sum()/(mb.sum()+1e-8))*.5
            # Penalize both local log-gap changes and whole-sequence duration drift.
            orig_a=torch.expm1(torch.clamp(batch[0][:,:,6].to(device),min=0.0))*ma; orig_b=torch.expm1(torch.clamp(batch[3][:,:,6].to(device),min=0.0))*mb
            ratio_a=(ga.sum(1)-orig_a.sum(1))/(orig_a.sum(1)+1.0); ratio_b=(gb.sum(1)-orig_b.sum(1))/(orig_b.sum(1)+1.0)
            duration_penalty=(ratio_a.square().mean()+ratio_b.square().mean())*.5
            objective=-attack_loss+a.utility_weight*(utility+duration_penalty); objective.backward(); opt_g.step()
            for q in attacker.parameters(): q.requires_grad_(True)
            losses_g.append(float(objective.detach()))
        rec={'epoch':epoch+1,'attacker_bce':float(np.mean(losses_a)),'protector_objective':float(np.mean(losses_g))}; history.append(rec); print(rec,flush=True)
    # Export: apply learned bounded gap multipliers to actual timestamps, then rebuild cyclical features.
    out=frame.copy(deep=True); delta_values=[]; ratios=[]
    generator.eval()
    with torch.no_grad():
        for i,row in frame.iterrows():
            arr=np.stack([np.asarray(z,dtype=np.float32) for z in row.features]); x=torch.tensor(arr[None,:,:],dtype=torch.float32,device=device)
            d=generator(x).cpu().numpy()[0]; ts=parse_ts(row.timestamps); gaps=np.diff(ts.asi8).astype(np.float64)/1e9
            mult=np.exp(d[1:]); newgaps=np.maximum(gaps*mult,0.0); ns=np.empty(len(ts),dtype=np.int64); ns[0]=ts.asi8[0]
            if len(ts)>1: ns[1:]=ns[0]+np.cumsum(np.rint(newgaps*1e9).astype(np.int64))
            pts=pd.to_datetime(ns,utc=True); from temporal_common import rebuild_features
            out.at[i,'timestamps']=list(pts.to_pydatetime()); out.at[i,'features']=rebuild_features(row.features,pts).tolist()
            old=(ts[-1]-ts[0]).total_seconds(); new=(pts[-1]-pts[0]).total_seconds(); ratios.append(new/old if old>0 else 1.); delta_values.extend(d.tolist())
    a.output.parent.mkdir(parents=True,exist_ok=True); out.to_parquet(a.output,index=False)
    report={'method':'learned_bounded_gap_warp','seed':a.seed,'epochs':a.epochs,'utility_weight':a.utility_weight,'max_multiplier':a.max_multiplier,'history':history,'duration_ratio_quantiles':np.quantile(ratios,[0,.01,.05,.5,.95,.99,1]).tolist(),'log_multiplier_quantiles':np.quantile(delta_values,[0,.01,.5,.99,1]).tolist(),'output':str(a.output),'limitations':['Protector training uses the Siamese-GRU attacker panel only; evaluate against independent attacker architectures.','The generator is trained on the existing train-pair construction and may overfit its pair distribution.','This is not differential privacy.']}
    write_json(report,a.output.with_name('report.json')); print('Saved',a.output)
if __name__=='__main__': main()
