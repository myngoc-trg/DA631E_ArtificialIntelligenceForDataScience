"""PyTorch architectures and learning loop; no data paths or evaluation logic."""
import random,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from .context import p1_modeling
from .config import NeuralNetworkConfig

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def fit_preprocessor(train,n,c):
    x,y=p1_modeling.make_xy(train,n,c)
    pre=p1_modeling.build_linear_preprocessor(n,c).set_params(sparse_threshold=0.0)
    arr=np.ascontiguousarray(pre.fit_transform(x),dtype=np.float32)
    mean,sd=float(y.mean()),float(y.to_numpy().std())
    if not np.isfinite(arr).all() or not np.isfinite(sd) or sd<=0:
        raise ValueError("Inspect nonfinite features or degenerate target.")
    return {"preprocessor":pre,"numeric":n,"categorical":c,"y_mean":mean,"y_sd":sd},arr

def transform(bundle,d):
    x,y=p1_modeling.make_xy(d,bundle["numeric"],bundle["categorical"])
    arr=np.ascontiguousarray(bundle["preprocessor"].transform(x),dtype=np.float32)
    if not np.isfinite(arr).all(): raise ValueError("Nonfinite transformed features.")
    return arr

def y_scaled(d,bundle):
    return ((d.Target.to_numpy()-bundle["y_mean"])/bundle["y_sd"]).astype(np.float32)

def unscale(pred,bundle):
    return pred*bundle["y_sd"]+bundle["y_mean"]

class StockMLP(nn.Module):
    """Use the selected hidden widths, with the same trunk for every architecture.

    MLP accepts k=0 because the tuning stage does not need GMM information.
    Hard/Soft append K inputs, and GMM-Gated combines K scalar outputs.
    """
    def __init__(self,p,k,name,config: NeuralNetworkConfig):
        super().__init__()
        if name not in ("MLP","Hard-MLP","Soft-MLP","GMM-Gated"):
            raise ValueError(f"Unknown architecture: {name}")
        if p < 1 or (name != "MLP" and k < 2):
            raise ValueError("Invalid dimensions for the requested architecture.")
        self.name=name
        extra=k if name in ("Hard-MLP","Soft-MLP") else 0
        layers=[]
        in_dim=p+extra
        for i,width in enumerate(config.hidden_layers):
            layers.extend([nn.Linear(in_dim,width),nn.ReLU()])
            # Match the original architecture: dropout after all hidden layers
            # except the final one, before the linear prediction head.
            if i < len(config.hidden_layers)-1:
                layers.append(nn.Dropout(config.dropout))
            in_dim=width
        self.trunk=nn.Sequential(*layers)
        self.head=nn.Linear(in_dim,k if name=="GMM-Gated" else 1)
    def forward(self,x,g):
        if self.name=="Hard-MLP":
            g_input=nn.functional.one_hot(g.argmax(1),num_classes=g.shape[1]).to(x.dtype)
            x=torch.cat([x,g_input],dim=1)
        elif self.name=="Soft-MLP":
            x=torch.cat([x,g],dim=1)
        out=self.head(self.trunk(x))
        return (out*g).sum(1,keepdim=True) if self.name=="GMM-Gated" else out

def loader(x,g,y,shuffle,seed=42,*,batch_size=8192):
    if not (len(x)==len(g)==len(y)): raise ValueError("Misaligned arrays.")
    ds=TensorDataset(torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)),
                     torch.from_numpy(np.ascontiguousarray(g,dtype=np.float32)),
                     torch.from_numpy(np.ascontiguousarray(y,dtype=np.float32).reshape(-1,1)))
    return DataLoader(ds,batch_size=batch_size,
                      shuffle=shuffle,generator=torch.Generator().manual_seed(seed),num_workers=0)

@torch.no_grad()
def predict(model,batches,device,*,collect_predictions=True):
    model.eval()
    preds=[]; sse=0.; total=0
    for x,g,y in batches:
        x,g,y=x.to(device),g.to(device),y.to(device)
        out=model(x,g)
        sse+=(out-y).square().sum().item(); total+=len(y)
        if collect_predictions:
            preds.append(out.cpu().numpy().ravel())
    return (np.concatenate(preds) if collect_predictions else None),sse/total

def train_model(name,seed,x,g,y,*,config: NeuralNetworkConfig,validation=None,epochs=None):
    """Fresh fit. With validation, restore best MSE checkpoint; without, run fixed epochs."""
    epochs=config.max_epochs if epochs is None else int(epochs)
    if not 1<=epochs<=config.max_epochs:
        raise ValueError("Epoch budget must be positive and no greater than the selected maximum.")
    seed_all(seed)
    device=get_device()
    model=StockMLP(x.shape[1],g.shape[1],name,config).to(device)
    train_loader=loader(x,g,y,True,seed,batch_size=config.batch_size)
    valid_loader=loader(*validation,False,seed) if validation is not None else None
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    criterion=nn.MSELoss()
    history=[]; best=float("inf"); best_state=None; waiting=0; best_epoch=0
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train(); total=0; loss_sum=0.
        for xb,gb,yb in train_loader:
            xb,gb,yb=xb.to(device),gb.to(device),yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out=model(xb,gb)
            if out.shape!=yb.shape: raise ValueError("Incorrect output shape.")
            loss=criterion(out,yb)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite training loss.")
            loss.backward(); optimizer.step()
            total+=len(yb); loss_sum+=loss.item()*len(yb)
        row={"epoch":epoch,"train_mse_scaled":loss_sum/total}
        if valid_loader is not None:
            _,vl=predict(model,valid_loader,device,collect_predictions=False)
            if not np.isfinite(vl): raise RuntimeError("Nonfinite validation MSE.")
            row["validation_mse_scaled"]=vl
            if vl<best:
                best=vl; best_epoch=epoch; waiting=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else: waiting+=1
        history.append(row)
        print(name,seed,row,flush=True)
        if valid_loader is not None and waiting>=config.patience: break
    if valid_loader is None:
        best_epoch=epochs
        best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model,pd.DataFrame(history),{"best_epoch":best_epoch,"epochs_run":len(history),
        "parameters":sum(p.numel() for p in model.parameters()),"seconds":time.perf_counter()-start}

def checkpoint(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
