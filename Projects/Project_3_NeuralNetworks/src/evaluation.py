"""Small adapter around P1 evaluation; keeps original spread scaling explicit."""
import numpy as np
import pandas as pd
from .shared import CFG, p1_modeling
from .config import HGB

def score(d,pred):
    pred=np.asarray(pred,dtype=float).reshape(-1)
    if len(pred)!=len(d) or not np.isfinite(pred).all():
        raise ValueError("Invalid or misaligned predictions.")
    if d.groupby("Date").size().min()<2*CFG.portfolio_size:
        raise ValueError("At least 400 stocks per date are needed for the fixed 200+200 portfolio.")
    if np.ptp(pred)==0:
        from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
        mse=mean_squared_error(d.Target,pred)
        return {"MAE":mean_absolute_error(d.Target,pred),"MSE":mse,"RMSE":np.sqrt(mse),
                "R2":r2_score(d.Target,pred),"MeanDailyIC":np.nan,
                "SpreadSharpeRatio":np.nan,"ValidICDates":0,"TotalDates":d.Date.nunique(),"MeanNormalizedSpread":np.nan},None,None
    m,ranked,ic,spread=p1_modeling.evaluate_predictions(d,pred,CFG)
    m=m.to_dict()
    m["RMSE"]=np.sqrt(m["MSE"])
    m["MeanNormalizedSpread"]=spread.mean()/CFG.portfolio_size
    m["ValidICDates"]=int(ic.notna().sum())
    m["TotalDates"]=len(ic)
    return m,ic,spread

def reference_specs():
    specs={"ridge":{"alpha":1000.0,"solver":"lsqr"}}
    if HGB:
        specs["hist_gradient_boosting"]={"learning_rate":.05,"max_iter":600,
          "max_depth":6,"l2_regularization":100.0,"early_stopping":False,
          "max_leaf_nodes":31,"min_samples_leaf":100}
    return specs

def fit_references(train,n,c):
    x,y=p1_modeling.make_xy(train,n,c)
    models={}
    for name,params in reference_specs().items():
        model=p1_modeling.build_model_pipeline(name,n,c,model_params=params)
        model.fit(x,y); models[name]=model
    return models

def score_references(models,d,n,c):
    x,_=p1_modeling.make_xy(d,n,c)
    for name,model in models.items():
        yield name,score(d,model.predict(x))
    # Momentum is a ranking score, not a future return estimate.
    m,ic,spread=score(d,d.Momentum20Days.to_numpy())
    yield "Momentum",({k:m[k] for k in ("MeanDailyIC","SpreadSharpeRatio","ValidICDates","TotalDates","MeanNormalizedSpread")},ic,spread)
    yield "Zero",score(d,np.zeros(len(d)))
