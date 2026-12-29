from dataclasses import dataclass
import numpy as np
try:
 import torch
 from torch import nn
 import torch.nn.functional as F
except ImportError:
 torch=None; nn=None; F=None

@dataclass
class CrossPlatformAdversarialConfig:
    input_dim:int
    representation_dim:int=32
    hidden_dim:int=128
    lambda_identity:float=1.0
    epochs:int=30
    batch_size:int=256
    learning_rate:float=1e-3
    seed:int=42
    device:str="cpu"

if torch is not None:
 class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,strength): ctx.strength=strength; return x.view_as(x)
    @staticmethod
    def backward(ctx,g): return -ctx.strength*g,None

class CrossPlatformAdversarialProtector:
    """Train a pair-task representation while adversarially suppressing identity cues.
    Binary pair_labels and binary identity_labels are expected by this reference head.
    """
    def __init__(self,config):
        if torch is None: raise ImportError("Install torch: pip install torch")
        self.c=config; torch.manual_seed(config.seed); self.device=torch.device(config.device)
        h,r,d=config.hidden_dim,config.representation_dim,config.input_dim
        self.encoder=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,r)).to(self.device)
        self.task=nn.Linear(r,1).to(self.device); self.identity=nn.Sequential(nn.Linear(r,h//2),nn.ReLU(),nn.Linear(h//2,1)).to(self.device)
        self.fitted=False
    def fit(self,X,pair_labels,identity_labels):
        X=torch.as_tensor(np.asarray(X),dtype=torch.float32,device=self.device)
        y=torch.as_tensor(np.asarray(pair_labels).reshape(-1,1),dtype=torch.float32,device=self.device)
        ids=torch.as_tensor(np.asarray(identity_labels).reshape(-1,1),dtype=torch.float32,device=self.device)
        if not(len(X)==len(y)==len(ids)): raise ValueError("Input and label lengths differ")
        opt=torch.optim.Adam(list(self.encoder.parameters())+list(self.task.parameters())+list(self.identity.parameters()),lr=self.c.learning_rate)
        for _ in range(self.c.epochs):
            for ix in torch.randperm(len(X),device=self.device).split(self.c.batch_size):
                z=self.encoder(X[ix]); a=self.task(z); b=self.identity(_GRL.apply(z,self.c.lambda_identity))
                loss=F.binary_cross_entropy_with_logits(a,y[ix])+F.binary_cross_entropy_with_logits(b,ids[ix])
                opt.zero_grad(); loss.backward(); opt.step()
        self.fitted=True; return self
    def transform(self,X):
        if not self.fitted: raise RuntimeError("Call fit first")
        self.encoder.eval()
        with torch.no_grad(): return self.encoder(torch.as_tensor(np.asarray(X),dtype=torch.float32,device=self.device)).cpu().numpy()
