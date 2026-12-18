"""Project 3's small adapter: common eligibility, full calendar, labeled splits."""
import numpy as np
import pandas as pd
from .shared import CFG, p2_data, p1_modeling, io
from .config import EXPERIMENT, FEATURE_PATH, AUDIT_PATH, RUN

KEYS = list(p2_data.KEYS)
CORE = list(p2_data.CORE)
REQUIRED_HISTORY = ["LogReturn1Day","Momentum20Days","Volatility20Days","Volatility60Days"]
META = KEYS + ["Target","Close","Volume","FinancialAvailableDate"]


def load_audit():
    """Read the feature contract used by all seven notebooks."""
    if not FEATURE_PATH.is_file() or not AUDIT_PATH.is_file():
        raise FileNotFoundError(f"Check the feature/audit pair in src/config.py: {FEATURE_PATH}, {AUDIT_PATH}")
    audit = io.read_json(AUDIT_PATH)
    if (audit.get("price_features_revision") != "2026-11-06" or
            audit.get("price_adjustment_timing") != "previous_observation_factor_within_stock"):
        raise ValueError("The audit does not identify the corrected Project 1 feature revision.")
    return audit


def feature_lists(audit):
    n, c = audit["numeric_features"], audit["categorical_features"]
    if len(set(n+c)) != len(n+c) or set(n+c) & {"Target","Date","SecuritiesCode","Prediction"}:
        raise ValueError("Invalid feature contract.")
    if not set(CORE + ["NoTradeFlag"]).issubset(n):
        raise ValueError("Missing GMM or eligibility input.")
    return n, c

def load_eligible(audit, end, *, final=False):
    """Reuse the Project 2 population rule, retaining the target and calendar features.

    A fresh full history is required even for 2021 because HistoryCount
    counts earlier stock records. Read only the permitted dates and columns.
    """
    end = pd.Timestamp(end)
    if end >= pd.Timestamp(CFG.test_start) and not final:
        raise ValueError("2021 must be opened only by notebook 07.")
    n, c = feature_lists(audit)
    d = pd.read_parquet(FEATURE_PATH, columns=list(dict.fromkeys(META+n+c)),
                        filters=[("Date","<=",end)], engine="pyarrow")
    d = p2_data.normalize_keys(d)
    if d.Date.isna().any() or d.Date.gt(end).any():
        raise ValueError("Invalid or future dates.")
    if pd.to_datetime(d.FinancialAvailableDate).gt(d.Date).any():
        raise ValueError("Future financial disclosures.")
    for col in n:
        d[col] = pd.to_numeric(d[col], errors="raise").replace([np.inf,-np.inf],np.nan)
    traded = d.Close.gt(0) & d.Volume.gt(0)
    calendar = pd.DatetimeIndex(d.loc[traded,"Date"].unique()).sort_values()
    history = d.groupby("SecuritiesCode",sort=False).cumcount()
    eligible = traded & d.NoTradeFlag.eq(0) & history.ge(60) & d[REQUIRED_HISTORY].notna().all(axis=1)
    labeled = eligible & np.isfinite(d.Target)
    exclusions = {"source_rows":len(d),"eligible_rows":int(eligible.sum()),
                "eligible_with_finite_target":int(labeled.sum())}
    result = d.loc[labeled, KEYS+["Target"]+n+c].sort_values(KEYS).reset_index(drop=True)
    exclusions["eligible_missing_or_nonfinite_target"] = int(eligible.sum()-labeled.sum())
    if result.empty: raise ValueError("No eligible labeled rows.")
    return result, calendar, exclusions

def cutoff(calendar, year):
    dates = calendar[calendar.year == year]
    if len(dates)<=CFG.purge_dates: raise ValueError("Not enough trading dates to purge.")
    return dates[-CFG.purge_dates-1]

def split_fold(dev, calendar, year):
    """Use P1 split with exact market-calendar cutoffs; do not purge twice."""
    train_end, valid_end = cutoff(calendar,year-1), cutoff(calendar,year)
    train, valid, _ = p1_modeling.walk_forward_split(
        dev, train_end=train_end, valid_start=f"{year}-01-01",
        valid_end=valid_end, purged_dates=0)
    if EXPERIMENT.profile == "smoke":
        train = p1_modeling.select_recent_dates(train,EXPERIMENT.smoke_train_dates)
        valid = p1_modeling.select_recent_dates(valid,EXPERIMENT.smoke_valid_dates)
    return train.reset_index(drop=True),valid.reset_index(drop=True)

def read_development():
    dev = pd.read_parquet(RUN / "development.parquet")
    dates = pd.DatetimeIndex(pd.read_csv(RUN / "market_dates.csv",parse_dates=["Date"]).Date)
    return dev,dates

def describe(d):
    return {"rows":len(d),"stocks":d.SecuritiesCode.nunique(),"dates":d.Date.nunique(),
            "start":d.Date.min(),"end":d.Date.max(),"min_stocks_per_date":int(d.groupby("Date").size().min())}

def final_training(dev,calendar):
    return dev.loc[dev.Date.le(cutoff(calendar,2020))].reset_index(drop=True)
