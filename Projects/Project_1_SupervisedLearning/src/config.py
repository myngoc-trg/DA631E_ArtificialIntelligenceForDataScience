from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ProjectConfig:
    """Shared Project 1 settings required by its reusable modeling functions."""

    random_seed: int = 42
    train_end: str = "2019-12-31"
    valid_start: str = "2020-01-01"
    valid_end: str = "2020-12-31"
    test_start: str = "2021-01-01"
    test_end: str = "2021-12-31"
    purge_dates: int = 2
    financial_lag_days: int = 1
    market_no_trade_threshold: float = 0.9
    portfolio_size: int = 200
    top_rank_weight_ratio: float = 2.09
    fast_train_dates: int = 378

    @property
    def timestamp_bounds(self) -> dict[str, pd.Timestamp]:
        return {name: pd.Timestamp(getattr(self, name)) for name in
                ("train_end", "valid_start", "valid_end", "test_start", "test_end")}


@dataclass(frozen=True)
class Candidate:
    name: str
    model_name: str
    params: dict[str, Any]


@dataclass
class TuningResults:
    fold_results: pd.DataFrame
    summary: pd.DataFrame
    daily_ic_record: dict
    daily_spread_record: dict
    candidates: dict[str, Candidate]

    def best_candidate(self, model_name: str | None = None) -> Candidate:
        rows = self.summary
        if model_name is not None:
            rows = rows.loc[rows["model_name"].eq(model_name)]
        if rows.empty:
            raise ValueError(f"No results for model_name={model_name!r}.")
        return self.candidates[rows.index[0]]


@dataclass(frozen=True)
class ExperimentConfig:
    """Define the experiment and validation procedure."""

    run_name: str = "smoke_01"
    profile: str = "smoke"

    validation_years: tuple[int, ...] = (2018, 2019, 2020)
    random_seeds: tuple[int, ...] = (42, 2020, 2026)

    smoke_train_dates: int = 25
    smoke_valid_dates: int = 10

    include_hgb: bool = True


@dataclass(frozen=True)
class NeuralNetworkConfig:
    """Define one neural network architecture and training configuration."""

    hidden_layers: tuple[int, ...] = (128, 64, 32)

    learning_rate: float = 0.001
    batch_size: int = 2048

    max_epochs: int = 30
    patience: int = 5

    dropout: float = 0.2
    weight_decay: float = 0.0001


@dataclass(frozen=True)
class GMMConfig:
    """Define the GMM specification selected in Project 2."""

    n_components: int = 10
    covariance_type: str = "full"

    n_init: int = 2
    max_iter: int = 300
    reg_covar: float = 1e-5
    tol: float = 1e-3

    random_seed: int = 24


@dataclass(frozen=True)
class ProjectPaths:
    """Define input and output file locations."""

    root: Path

    @property
    def project_1(self) -> Path:
        return self.root.parent / "Project_1_SupervisedLearning"

    @property
    def project_2(self) -> Path:
        return self.root.parent / "Project_2_UnsupervisedLearning"

    @property
    def features(self) -> Path:
        return (
            self.project_1
            / "data"
            / "processed"
            / "features_table.parquet"
        )

    @property
    def feature_audit(self) -> Path:
        return self.project_1 / "reports" / "features_audit.json"

    @property
    def results(self) -> Path:
        return self.root / "results"

    def ensure_output_dirs(self) -> None:
        self.results.mkdir(parents=True, exist_ok=True)
