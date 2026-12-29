import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from attackers.common import ROOT, MODELS, save_result

torch.set_num_threads(4)

class MultiBranchMLP(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.branches=nn.ModuleList([
            nn.Sequential(nn.Linear(d,48),nn.ReLU(),nn.Dropout(.15),nn.Linear(48,24),nn.ReLU())
            for d in dims
        ])
        self.head=nn.Sequential(nn.Linear(24*len(dims),64),nn.ReLU(),
                                nn.Dropout(.2),nn.Linear(64,1))
    def forward(self,*xs):
        z=[branch(x) for branch,x in zip(self.branches,xs)]
        return self.head(torch.cat(z,dim=1)).squeeze(1)

class MultimodalAttacker:
    """Late-fusion attacker over available temporal, spatial and activity feature groups."""
    def __init__(self,epochs=20,batch_size=256,lr=1e-3,seed=42):
        self.epochs,self.batch_size,self.lr,self.seed=epochs,batch_size,lr,seed

    def run(self):
        df=pd.read_parquet(ROOT/"data/multimodal/xsitetraj_features.parquet")
        masks_path=ROOT/"data/multimodal/modality_masks.parquet"
        if masks_path.exists():
            masks=pd.read_parquet(masks_path)
            df=df.merge(masks,on=["unified_user_id","platform"],how="left",suffixes=("","_mask"))
        excluded={"source_user_id","split","platform_count","text_available","temporal_available",
                  "spatial_available","mobility_available","interaction_available","metadata_available"}
        numeric=[c for c in df.select_dtypes(include=[np.number]).columns if c not in excluded]
        temporal=[c for c in numeric if any(k in c for k in ("hour","weekday","inter_event","activity_span"))]
        spatial=[c for c in numeric if any(k in c for k in ("spatial","centroid","radius","distance","cell"))]
        activity=[c for c in numeric if c not in set(temporal+spatial)]
        groups=[g for g in (temporal,spatial,activity) if g]
        if len(groups)<2: raise ValueError("Insufficient feature groups for multimodal model.")
        rng=np.random.default_rng(self.seed)
        pairs={}
        for split in ("train","validation","test"):
            part=df[df.split==split]
            # Use stable dataframe indices to map rows.
            part_indices=part.index.to_list()
            local={}
            for ix in part_indices:
                r=df.loc[ix]
                local.setdefault(r.unified_user_id,{})[r.platform]=ix
            pos=[]
            for uid,ps in local.items():
                keys=sorted(ps)
                for i in range(len(keys)):
                    for j in range(i+1,len(keys)):
                        pos.append((ps[keys[i]],ps[keys[j]],1))
            neg=[]
            users=list(local)
            for uid,ps in local.items():
                for p1 in ps:
                    for p2 in ps:
                        if p1>=p2:continue
                        cand=[u for u in users if u!=uid and p2 in local[u]]
                        if cand:
                            other=cand[int(rng.integers(len(cand)))]
                            neg.append((ps[p1],local[other][p2],0))
            rng.shuffle(neg); pairs[split]=pos+neg[:len(pos)]; rng.shuffle(pairs[split])
        matrices=[]
        for cols in groups:
            X=df[cols].to_numpy(dtype=np.float32)
            X=np.nan_to_num(X,nan=0,posinf=0,neginf=0)
            tr=df.split.to_numpy()=="train"
            mu=X[tr].mean(axis=0); sd=X[tr].std(axis=0); sd[sd<1e-6]=1
            matrices.append((X-mu)/sd)
        def pair_arrays(rows):
            branch=[]
            for X in matrices:
                branch.append(np.stack([
                    np.concatenate([np.abs(X[a]-X[b]),X[a]*X[b]])
                    for a,b,_ in rows
                ]).astype(np.float32))
            y=np.array([v for _,_,v in rows],dtype=np.float32)
            return branch,y
        train_x,ytr=pair_arrays(pairs["train"])
        val_x,yv=pair_arrays(pairs["validation"])
        model=MultiBranchMLP([x.shape[1] for x in train_x])
        opt=torch.optim.Adam(model.parameters(),lr=self.lr)
        loss_fn=nn.BCEWithLogitsLoss()
        def make_loader(xs,y,shuffle):
            ds=TensorDataset(*[torch.tensor(x) for x in xs],torch.tensor(y))
            return DataLoader(ds,batch_size=self.batch_size,shuffle=shuffle)
        train=make_loader(train_x,ytr,True); val=make_loader(val_x,yv,False)
        best=float("inf"); state=None
        for ep in range(self.epochs):
            model.train()
            for batch in train:
                *xs,y=batch; opt.zero_grad(); loss=loss_fn(model(*xs),y); loss.backward(); opt.step()
            model.eval(); losses=[]
            with torch.no_grad():
                for batch in val:
                    *xs,y=batch; losses.append(loss_fn(model(*xs),y).item())
            vl=float(np.mean(losses))
            print(f"Multimodal MLP epoch {ep+1}/{self.epochs}: val_loss={vl:.4f}")
            if vl<best:best=vl;state={k:v.cpu().clone() for k,v in model.state_dict().items()}
        if state:model.load_state_dict(state)
        torch.save({"state_dict":model.state_dict(),"feature_groups":groups},
                   MODELS/"multimodal_mlp.pt")
        for split in ("validation","test"):
            xs,ys=pair_arrays(pairs[split]); loader=make_loader(xs,ys,False)
            scores=[]; model.eval()
            with torch.no_grad():
                for batch in loader:
                    *xb,y=batch; scores.extend(torch.sigmoid(model(*xb)).numpy())
            scores=np.asarray(scores); ys=ys.astype(int)
            save_result("multimodal_mlp",split,ys,(scores>=.5).astype(int),scores)
