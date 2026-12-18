"""Only the integration code is new; preprocessing/EM come from Project 2."""
import numpy as np
import pandas as pd
from .context import p2_data,p2_modeling
from .data import CORE
from .config import GMM

def fit_gate(train):
    pre=p2_data.make_preprocessor()
    u=pre.fit_transform(train[CORE])
    g=p2_modeling.fit_gmm(u,k=GMM.n_components,covariance=GMM.covariance_type,
                          random_seed=GMM.random_seed,option=GMM.options)
    if not g.converged_: raise RuntimeError("GMM did not converge. Inspect the training features and previous P2 diagnostics.")
    return {"preprocessor":pre,"model":g,"features":CORE,
            "train_rows":len(train),"train_start":str(train.Date.min()),
            "train_end":str(train.Date.max())}

def responsibilities(gate,d,batch_size=20000):
    ps=[]; ll=[]
    for start in range(0,len(d),batch_size):
        u=gate["preprocessor"].transform(d.iloc[start:start+batch_size][gate["features"]])
        ps.append(gate["model"].predict_proba(u).astype(np.float32))
        ll.append(gate["model"].score_samples(u))
    p=np.concatenate(ps); log_density=np.concatenate(ll)
    if not np.isfinite(p).all() or not np.isfinite(log_density).all() or not np.allclose(p.sum(1),1,atol=1e-6):
        raise ValueError("Invalid GMM output.")
    return p,log_density

def diagnose(p,ll):
    h=-(p*np.log(np.clip(p,1e-30,1))).sum(1)/np.log(p.shape[1])
    return {"n":len(p),"mean_log_density":float(ll.mean()),"p01_log_density":float(np.quantile(ll,.01)),
            "mean_max_prob":float(p.max(1).mean()),"mean_entropy":float(h.mean()),
            "min_soft_share":float(p.mean(0).min())}
