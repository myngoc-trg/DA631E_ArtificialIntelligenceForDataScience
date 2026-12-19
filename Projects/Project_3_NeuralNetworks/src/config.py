"""This module defines the experimental settings, reference neural network
configuration, GMM specification, file paths and hyperparameter candidates.

All notebooks use this shared configuration. Edit this module before
starting a new experiment rather than changing settings in individual
notebooks.

Shared settings, including chronological splits, target purging,
financial information lag and portfolio construction, are inherited
from Project 1 through ProjectConfig imported in shared.py.
"""
from __future__ import annotations

from dataclasses import dataclass, replace, fields, asdict
from pathlib import Path
import math
import re


# EXPERIMENT CONFIGURATION
@dataclass(frozen=True)
class ExperimentConfig:
    """
    Define the experimental design, execution profile and model
    configurations included in a run.
    """
    # EDIT RUN SETTINGS HERE before starting notebook 01, then restart all kernels.
    # run_name selects results/<run_name>; it does not select the execution profile.
    run_name: str = "full_00"
    
    # Execution profile:
    #   "smoke": reduced experiment for checking the complete workflow.
    #   "full" : complete experiment for model selection and evaluation.
    #
    # Only profile="smoke" activates the smoke_* limits below.
    profile: str = "full"
    validation_years: tuple[int, ...] = (2018, 2019, 2020)
    # Neural network architectures included in the architecture comparison
    models: tuple[str, ...] = ("MLP", "Hard-MLP", "Soft-MLP", "GMM-Gated")
    seeds: tuple[int, ...] = (42, 123, 2026)  # Use the same set of random seeds across architectures 
    tuning_seed: int = 42  # one seed across all full tuning folds to limit cost
    
    smoke_train_dates: int = 25
    smoke_valid_dates: int = 10
    smoke_epochs: int = 2
    
    # Include HistGradientBoostingRegressor as the supervised baseline
    # from Project 1. The baseline is disabled in smoke 
    include_hgb: bool = True  

    def __post_init__(self):
        if self.profile not in ("smoke", "full") or not re.fullmatch(r"[A-Za-z0-9_-]+", self.run_name):
            raise ValueError("Choose a valid profile and simple run name in src/config.py.")
        if self.validation_years != (2018, 2019, 2020):
            raise ValueError("This project uses the predeclared 2018–2020 validation years.")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Use distinct training seeds.")


# NEURAL NETWORK CONFIGURATION
@dataclass(frozen=True)
class NeuralNetworkConfig:
    """
    Represent one complete neural network configuration.

    The default values define the reference configuration against which
    alternative hyperparameter configurations are compared.
    """
    
    hidden_layers: tuple[int, ...] = (128, 64, 32)
    learning_rate: float = 0.001
    batch_size: int = 2048
    max_epochs: int = 30
    
    # Loss function
    loss_function: str = "mse"
    huber_delta: float = 1.0
    
    # Maximum number of consecutive epochs without improvement in the
    # monitored validation metric before early stopping is triggered
    patience: int = 5
    dropout: float = 0.2
    
    # Weight decay coefficient used by the optimizer to regularize
    # network parameters
    weight_decay: float = 0.0001


    # Configuration validation
    def __post_init__(self):
        """
        Validate hyperparameter values immediately after initialization.

        Detect invalid configurations before starting model training,
        rather than encountering errors during an experiment.
        """
        
        if not self.hidden_layers or any(type(h) is not int or h < 1 for h in self.hidden_layers):
            raise ValueError("hidden_layers must contain positive integers.")
        if any(type(v) is not int or v < 1 for v in (self.batch_size,self.max_epochs,self.patience)):
            raise ValueError("Batch size, epochs and patience must be positive integers.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative.")
        if self.loss_function not in ("mse", "huber"):
            raise ValueError("Unsupported loss function.")

        if not math.isfinite(self.huber_delta) or self.huber_delta <= 0:
            raise ValueError("Huber delta must be finite and positive.")

    # Configuration reconstruction
    @classmethod

    def from_record(cls, record):
        """
        Reconstruct a neural network configuration from a saved JSON record.

        Used when transferring a selected configuration between notebooks
        without manually reentering hyperparameter values.
        """
        if set(record) != {f.name for f in fields(cls)}:
            raise ValueError("Training configuration does not match the current schema.")
        return cls(**{**record, "hidden_layers":tuple(record["hidden_layers"])})



# GAUSSIAN MIXTURE MODEL CONFIGURATION
@dataclass(frozen=True)
class GMMConfig:
    """
    GMM specification inherited from the Project 2 density-model search
    (D/full/10).

    The same GMM specification is used across the cluster-conditioned
    neural network architectures to keep the clustering conditions
    consistent during architecture comparison.
    """
    
    n_components: int = 10

    # Estimate a separate unrestricted covariance matrix for each component
    covariance_type: str = "full"

    # Number of independent initialization attempts.
    n_init: int = 2

    # Maximum number of expectation-maximization (EM) iterations
    # per initialization attempt.
    max_iter: int = 300

    # Regularization added to the diagonal of each covariance matrix
    # to reduce numerical instability and singular covariance estimates.
    reg_covar: float = 1e-5

    # Convergence tolerance for the EM algorithm.
    tol: float = 1e-3

    # Use K-means to initialize the mixture responsibilities.
    init_params: str = "kmeans"

    # Separate random seed for GMM estimation to control randomness
    # independently of neural network training.
    random_seed: int = 24

    @property
    def options(self) -> dict:
        """
        Return the GMM estimation options accepted by GaussianMixture.

        Component count, covariance structure and random seed are
        maintained as separate configuration attributes.
        """
        return {key:getattr(self,key) for key in
                ("n_init","max_iter","reg_covar","tol","init_params")}



# PROJECT DIRECTORY AND INPUT PATHS
@dataclass(frozen=True)
class ProjectPaths:
    """
    Centralize paths to shared project resources and experiment outputs.

    Relative paths are derived from the location of Project 3 
    """
    
    root: Path# Root directory of Project 3
    # Paths relative to the directory containing both inputs.
    # The feature table and audit file must correspond to the same
    # feature engineering revision
    feature_file: str = "data/processed/features_table.parquet"
    audit_file: str = "reports/features_audit.json"

    @property
    def project_1(self) -> Path:
        return self.root.parent / "Project_1_SupervisedLearning"

    @property
    def project_2(self) -> Path:
        return self.root.parent / "Project_2_UnsupervisedLearning"

    @property
    def feature_root(self) -> Path:
        """Prefer Project 1 and keep transferred inputs together."""
        for base in (self.project_1, self.root):
            if (base / self.feature_file).is_file() and (base / self.audit_file).is_file():
                return base
        return self.project_1

    @property
    def features(self) -> Path:
        """Path to the processed feature table generated in Project 1."""
        return self.feature_root / self.feature_file

    @property
    def feature_audit(self) -> Path:
        """Path to the feature audit file generated in Project 1."""
        return self.feature_root / self.audit_file

    @property
    def results(self) -> Path:
        """Root directory for Project 3 experimental outputs."""
        return self.root / "results"


#  INITIALIZE SHARED CONFIGURATION OBJECTS
EXPERIMENT = ExperimentConfig()
REFERENCE = NeuralNetworkConfig()
GMM = GMMConfig()
PATHS = ProjectPaths(root=Path(__file__).resolve().parents[1])

def tuning_candidates(
    reference: NeuralNetworkConfig = REFERENCE
    ,*
    ,smoke: bool = False
):
    """Construct candidates by modifying one factor relative to the reference."""

    candidates = {
        # Reference configuration
        "reference": reference

        # Network capacity
        ,"smaller_network": replace(reference, hidden_layers=(64, 32))
        ,"larger_network": replace(reference, hidden_layers=(256, 128, 64))

        # Learning rate
        ,"lower_lr": replace(reference, learning_rate=0.0005)
        ,"very_low_lr": replace(reference, learning_rate=0.0001)
        ,"higher_lr": replace(reference, learning_rate=0.003)

        # Dropout regularization
        ,"no_dropout": replace(reference, dropout=0.0)
        ,"stronger_dropout": replace(reference, dropout=0.4)

        # Weight decay regularization
        ,"no_weight_decay": replace(reference, weight_decay=0.0)
        ,"stronger_weight_decay": replace(reference, weight_decay=0.001)
    }

    # Restrict the number of candidates and epochs when checking the workflow.
    if smoke:
        candidates = {
            name: replace(candidates[name], max_epochs=EXPERIMENT.smoke_epochs)
            for name in ("reference", "smaller_network", "lower_lr")
        }

    # Prevent redundant experiments with identical configurations.
    if len(set(candidates.values())) != len(candidates):
        raise ValueError("Some candidates are identical.")

    return candidates


# Effective workload and paths shared by the notebooks and data adapters.
ROOT = PATHS.root
P1, P2 = PATHS.project_1, PATHS.project_2
FEATURE_PATH, AUDIT_PATH = PATHS.features, PATHS.feature_audit
RUN = PATHS.results / EXPERIMENT.run_name
SMOKE = EXPERIMENT.profile == "smoke"
YEARS = (2020,) if SMOKE else EXPERIMENT.validation_years
SEEDS = (EXPERIMENT.tuning_seed,) if SMOKE else EXPERIMENT.seeds
HGB = not SMOKE and EXPERIMENT.include_hgb
CANDIDATES = tuning_candidates(REFERENCE, smoke=SMOKE)


def print_run_settings():
    """Display the effective training settings, including profile reductions."""
    print("Configuration file:", __file__)
    print("Run name:", EXPERIMENT.run_name)
    print("Profile:", EXPERIMENT.profile)
    print("Results directory:", RUN)
    print("Configured validation years:", EXPERIMENT.validation_years)
    print("Effective validation years:", YEARS)
    print("Architecture seeds:", SEEDS, "| Tuning seed:", EXPERIMENT.tuning_seed)
    print("Training dates per fold:", EXPERIMENT.smoke_train_dates if SMOKE else "all eligible dates")
    print("Validation dates per fold:", EXPERIMENT.smoke_valid_dates if SMOKE else "all eligible dates")
    print("Tuning candidates:", len(CANDIDATES))
    print("Epoch limit per candidate:", {name: cfg.max_epochs for name, cfg in CANDIDATES.items()})
    print("Neural architectures:", EXPERIMENT.models)
    print("HGB baseline:", "enabled" if HGB else "disabled")
    print("Final refit and historical test:", "available after selection" if not SMOKE else "disabled")
