"""Summarize comparable validation runs and serialize the chosen configuration.

No model training or dataset reads. This is separate from PyTorch so the
scientific selection rule can be tested independently of hardware.
"""
from dataclasses import asdict
import numpy as np
import pandas as pd
from .config import NeuralNetworkConfig


def summarize_tuning(metrics, candidates, years, seed):
    """Equal year weights, one common seed; fail on missing/duplicate runs."""
    expected={(c,y,seed) for c in candidates for y in years}
    actual=set(metrics[["candidate","fold","seed"]].itertuples(index=False,name=None))
    if actual != expected or len(metrics) != len(expected):
        raise ValueError("Tuning must contain exactly one run per candidate and fold.")
    required=["MeanDailyIC","MSE","RMSE","MAE","R2"]
    if not np.isfinite(metrics[required].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite validation metric; inspect predictions before selection.")
    if not metrics.ValidICDates.eq(metrics.TotalDates).all() or (metrics.TotalDates<=0).any():
        raise ValueError("Incomplete daily IC coverage; no selective date deletion.")
    # All candidates within a fold must have the same number of evaluation dates.
    if (metrics.groupby("fold").TotalDates.nunique()!=1).any():
        raise ValueError("Different date coverage within a validation fold.")
    result=metrics.groupby("candidate",as_index=False)[required].mean()
    result["fold_IC_sd"]=result.candidate.map(metrics.groupby("candidate").MeanDailyIC.std())
    # Exact ties: smaller raw-unit MSE, then deterministic candidate name.
    return result.sort_values(["MeanDailyIC","MSE","candidate"],ascending=[False,True,True]).reset_index(drop=True)


def tuning_plan(summary, candidates, *, profile, years, seed):
    """Record settings (not only the name) to construct subsequent networks."""
    winner=str(summary.iloc[0].candidate)
    return {"profile":profile,"selected_candidate":winner,
            "neural_config":asdict(candidates[winner]),"tuning_seed":seed,
            "fold_years":list(years),"candidate_names":list(candidates),
            "selection_rule":"max equal-fold mean daily IC; lower MSE, then name on exact ties",
            "checkpoint_metric":"validation MSE","full_final_allowed":profile=="full"}


def selected_config(plan, candidates, profile):
    """Do not silently substitute reference settings for the tuned winner."""
    if plan["profile"]!=profile or plan["selected_candidate"] not in candidates:
        raise ValueError("Tuning plan is inconsistent with this run.")
    result=NeuralNetworkConfig.from_record(plan["neural_config"])
    if result!=candidates[plan["selected_candidate"]]:
        raise ValueError("Tuning plan settings do not match the recorded candidate.")
    return result
