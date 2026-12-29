from dataclasses import dataclass
import numpy as np
try:
 import torch
 from torch import nn
 import torch.nn.functional as F
except ImportError:
 torch=None; nn=None; F=None

@dataclass
class MultimodalAdversarialConfig:
    modality_dims:dict
    representation_dim:int=32
    hidden_dim:int=64
    lambda_identity:float=1.0
    epochs:int=30
    batch_size:int=128
    learning_rate:float=1e-3
    seed:int=42
    device:str="cpu"

if torch is not None:
 class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,strength): ctx.strength=strength; return x.view_as(x)
    @staticmethod
    def backward(ctx,g): return -ctx.strength*g,None

class ModalityAwareAdversarialProtector:
    """Separate modality encoders and shared fusion; binary utility/identity heads."""
    def __init__(self,config):
        if torch is None: raise ImportError("Install torch: pip install torch")
        if not config.modality_dims: raise ValueError("No modality dimensions provided")
        self.c=config; self.names=list(config.modality_dims); torch.manual_seed(config.seed); self.device=torch.device(config.device)
        h,r=config.hidden_dim,config.representation_dim
        self.encoders=nn.ModuleDict({k:nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,r)) for k,d in config.modality_dims.items()}).to(self.device)
        self.fusion=nn.Sequential(nn.Linear(r*len(self.names),h),nn.ReLU(),nn.Linear(h,r)).to(self.device)
        self.utility=nn.Linear(r,1).to(self.device); self.identity=nn.Sequential(nn.Linear(r,h//2),nn.ReLU(),nn.Linear(h//2,1)).to(self.device)
        self.fitted=False
    def _encode(self,mods):
        parts=[self.encoders[k](torch.as_tensor(np.asarray(mods[k]),dtype=torch.float32,device=self.device)) for k in self.names]
        return self.fusion(torch.cat(parts,dim=1))
    def fit(self,modalities,utility_labels,identity_labels):
        if set(modalities)!=set(self.names): raise ValueError("Modality keys mismatch")
        n=len(utility_labels)
        if any(len(v)!=n for v in modalities.values()) or len(identity_labels)!=n: raise ValueError("Lengths differ")
        y=torch.as_tensor(np.asarray(utility_labels).reshape(-1,1),dtype=torch.float32,device=self.device)
        ids=torch.as_tensor(np.asarray(identity_labels).reshape(-1,1),dtype=torch.float32,device=self.device)
        params=list(self.encoders.parameters())+list(self.fusion.parameters())+list(self.utility.parameters())+list(self.identity.parameters())
        opt=torch.optim.Adam(params,lr=self.c.learning_rate)
        arrays={k:np.asarray(v) for k,v in modalities.items()}
        for _ in range(self.c.epochs):
            for ix in torch.randperm(n,device=self.device).split(self.c.batch_size):
                batch={k:v[ix.cpu().numpy()] for k,v in arrays.items()}; z=self._encode(batch)
                a=self.utility(z); b=self.identity(_GRL.apply(z,self.c.lambda_identity))
                loss=F.binary_cross_entropy_with_logits(a,y[ix])+F.binary_cross_entropy_with_logits(b,ids[ix])
                opt.zero_grad(); loss.backward(); opt.step()
        self.fitted=True; return self
    def transform(self,modalities):
        if not self.fitted: raise RuntimeError("Call fit first")
        self.encoders.eval(); self.fusion.eval()
        with torch.no_grad(): return self._encode(modalities).cpu().numpy()
