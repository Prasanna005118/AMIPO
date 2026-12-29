import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from attackers.common import ROOT, MODELS, save_result

torch.set_num_threads(4)

class SiamesePairNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n_features,128),nn.ReLU(),
                                   nn.Dropout(.2),nn.Linear(128,64),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
    def forward(self,a,b):
        ea,eb=self.encoder(a),self.encoder(b)
        return self.head(torch.cat([torch.abs(ea-eb),ea*eb],dim=1)).squeeze(1)

class CrossPlatformAttacker:
    def __init__(self,epochs=20,batch_size=256,lr=1e-3,seed=42):
        self.epochs,self.batch_size,self.lr,self.seed=epochs,batch_size,lr,seed

    def run(self):
        df=pd.read_parquet(ROOT/"data/cross_platform/xsitetraj_pairs.parquet")
        a_cols=[c for c in df.columns if c.startswith("a_")]
        bases=[c[2:] for c in a_cols if "b_"+c[2:] in df.columns
               and pd.api.types.is_numeric_dtype(df[c])
               and pd.api.types.is_numeric_dtype(df["b_"+c[2:]])]
        if not bases: raise ValueError("Could not identify paired a_/b_ features.")
        A=df[["a_"+x for x in bases]].to_numpy(dtype=np.float32)
        B=df[["b_"+x for x in bases]].to_numpy(dtype=np.float32)
        A=np.nan_to_num(A,nan=0,posinf=0,neginf=0); B=np.nan_to_num(B,nan=0,posinf=0,neginf=0)
        mean=np.mean(np.concatenate([A[df.split=="train"],B[df.split=="train"]]),axis=0)
        std=np.std(np.concatenate([A[df.split=="train"],B[df.split=="train"]]),axis=0)
        std[std<1e-6]=1
        A=(A-mean)/std; B=(B-mean)/std
        model=SiamesePairNet(A.shape[1])
        opt=torch.optim.Adam(model.parameters(),lr=self.lr)
        loss_fn=nn.BCEWithLogitsLoss()
        def loader(split,shuffle):
            ix=np.flatnonzero(df.split.to_numpy()==split)
            ds=TensorDataset(torch.tensor(A[ix]),torch.tensor(B[ix]),
                             torch.tensor(df.label.to_numpy()[ix],dtype=torch.float32))
            return DataLoader(ds,batch_size=self.batch_size,shuffle=shuffle)
        train=loader("train",True); val=loader("validation",False)
        best=float("inf"); state=None
        for ep in range(self.epochs):
            model.train()
            for a,b,y in train:
                opt.zero_grad(); loss=loss_fn(model(a,b),y); loss.backward(); opt.step()
            model.eval(); losses=[]
            with torch.no_grad():
                for a,b,y in val: losses.append(loss_fn(model(a,b),y).item())
            vl=float(np.mean(losses))
            print(f"Cross-platform Siamese epoch {ep+1}/{self.epochs}: val_loss={vl:.4f}")
            if vl<best: best=vl; state={k:v.cpu().clone() for k,v in model.state_dict().items()}
        if state:model.load_state_dict(state)
        torch.save({"state_dict":model.state_dict(),"mean":mean,"std":std,"features":bases},
                   MODELS/"cross_platform_siamese.pt")
        model.eval()
        for split in ("validation","test"):
            ix=np.flatnonzero(df.split.to_numpy()==split)
            scores=[]
            with torch.no_grad():
                for start in range(0,len(ix),self.batch_size):
                    ids=ix[start:start+self.batch_size]
                    scores.extend(torch.sigmoid(model(torch.tensor(A[ids]),torch.tensor(B[ids]))).numpy())
            y=df.label.to_numpy()[ix].astype(int); s=np.asarray(scores)
            save_result("cross_platform_siamese",split,y,(s>=.5).astype(int),s,
                        df.iloc[ix][["identity_a","identity_b","platform_pair"]].reset_index(drop=True))
