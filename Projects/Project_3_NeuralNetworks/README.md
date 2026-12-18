# Mini Project 3 – Neural Networks (revision 2)

**DA631E · JPX Tokyo Stock Exchange Prediction**

Does a GMM representation of stock-date market conditions help a neural network predict future stock returns or rank stocks better? The first experiment tunes a conventional MLP. The second compares that MLP with hard-cluster, soft-cluster and GMM-gated networks under the selected common training settings.

## 1. Replace the previous Project 3 implementation

This archive is a complete replacement for the **first delivered Project 3 code and notebooks**, not merely an extra notebook. Keep your own written findings and earlier outputs in an archive. Do not mix the six original notebooks with the seven revised ones.

1. Extract the archive in a temporary local directory.
2. Back up or commit your current Project 3 folder, including any notebook edits. Keep `results/` and personal notes separately if you want to inspect them later.
3. Copy the new `src/`, `notebooks/`, `tests/`, `requirements.txt`, `README.md` and `.gitignore` into Project 3, replacing their old counterparts. Remove the old notebooks listed below and remove the old top-level `settings.py`. If you have other independently written files, do not delete them.
4. Open the new notebooks in fresh kernels. Use a new run name; the previous stage files cannot be reused under the revised protocol.

### Notebook replacements

| Previous notebook | Revised notebook | Main change |
|---|---|---|
| `01_data_and_splits.ipynb` | `01_data_and_splits.ipynb` | Updated configuration import, file outputs and 7-stage protocol. |
| `02_gmm_representation.ipynb` | `02_gmm_representation.ipynb` | Uses the same GMM design via the new config. |
| None | `03_neural_network_hyperparameter_tuning.ipynb` | New baseline MLP search with persisted tuning plan. |
| `03_neural_network_training.ipynb` | `04_neural_network_architecture_comparison.ipynb` | Reads selected configuration; compares four neural architectures. |
| `04_validation_and_selection.ipynb` | `05_validation_and_selection.ipynb` | Combines tuning and architecture decisions; freezes refit settings. |
| `05_final_refit.ipynb` | `06_final_refit.ipynb` | Refits dynamically constructed networks using frozen config. |
| `06_historical_test.ipynb` | `07_historical_test.ipynb` | Loads exact architecture and checkpoint from the frozen plan. |

### Code changes

| File | Action |
|---|---|
| `settings.py` | Remove. Replaced by `src/config.py`, containing immutable dataclass configurations. |
| `src/config.py` | New. Experiment, neural network, GMM and path configurations; tuning candidates. |
| `src/context.py` | Replace. Resolve shared modules, record configuration and hashes, check the 7-stage protocol. |
| `src/data.py` | Replace. Same eligibility and walk-forward adapter; updated configuration access and final-test guard. |
| `src/gmm.py` | Replace. Same Project 2 fit functions; read the dataclass options. |
| `src/neural.py` | Replace. The layer widths, learning rate, batch size, dropout, weight decay, patience and epoch budget now follow the selected configuration rather than constants. |
| `src/selection.py` | New. Testable candidate ranking, plan serialization and configuration validation. |
| `src/evaluation.py` | Replace. Retains the Project 1 metrics and records constant-prediction date coverage. |
| `tests/test_protocol.py` | Replace. Updated dynamic architecture and added training smoke check. |
| `tests/test_selection.py` | New. Tests candidate equality, tie-breaking, complete fold coverage and configuration serialization. |

No edits to either earlier project's source files or data are required for this revision.

## 2. Directory and data contract

```text
<common directory>/
├── Project_1_SupervisedLearning/
│   ├── src/                         # corrected Project 1 source
│   ├── data/processed/features_table.parquet
│   └── reports/features_audit.json
├── Project_2_UnsupervisedLearning/
│   └── src/                         # original GMM functions and feature definitions
└── Project_3_NeuralNetworks/
    ├── src/
    │   ├── config.py
    │   ├── context.py
    │   ├── data.py
    │   ├── gmm.py
    │   ├── neural.py
    │   ├── selection.py
    │   └── evaluation.py
    ├── notebooks/                   # seven notebooks
    ├── tests/
    ├── requirements.txt
    └── results/                     # created locally, not committed
```

The dataset and prior projects are not included. The Project 1 parquet must contain the corrected price features, Target, FinancialAvailableDate and audited predictors. The default paths are in `ProjectPaths` in `src/config.py`. If the local filenames differ, set both paths explicitly to the matching corrected feature table and audit. The audit must record `price_features_revision = 2026-11-06` and `price_adjustment_timing = previous_observation_factor_within_stock`. Matching the audit to the actual regenerated parquet remains your responsibility. If the table is missing, regenerate it using the corrected Project 1 feature-engineering notebook; do not rename a stale table as a substitute.

Project 2's `development_features.parquet` was designed for clustering and omits the target and categorical predictors. This project creates its own eligible labeled development cache from Project 1, using Project 2's eight-feature CORE and eligibility criteria. The GMM's parameters are re-estimated on each fold rather than downloaded from Project 2's later fitted model.

## 3. Environment

Open a terminal from the Project 3 directory, activate the intended Python environment and run:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name jpx-nn --display-name "Python (JPX NN)"
python -m unittest discover -s tests -v
```

Select **Python (JPX NN)** in VS Code. If your existing environment cannot install all packages, use a separate Python 3.12 environment. The code selects CUDA, Apple MPS or CPU automatically. GPU acceleration helps the neural loop, but GMM and HGB fitting still run on CPU. Keep the environment unchanged throughout a run. Load only trusted checkpoints and joblib files.

## 4. Notebook order and connections

| Notebook | Question to answer | Main file(s) passed forward |
|---|---|---|
| 01 Data and splits | What is the study population? Which information is available at prediction time? | `development.parquet`, `market_dates.csv`, `folds.csv` |
| 02 GMM representation | What do conditional component probabilities describe, and how do they change across years? | `gmm_<year>.joblib`, diagnostics |
| 03 Hyperparameter tuning | What happens when capacity, learning rate or regularization is changed in a baseline MLP? | `tuning_metrics.csv`, `tuning_history.csv`, `tuning_summary.csv`, `tuning_plan.json` |
| 04 Architecture comparison | Does hard or soft membership improve prediction under common training settings? | `validation_metrics.csv`, `training_history.csv`, `validation_daily.csv`, checkpoints |
| 05 Validation and selection | How stable is performance across years and seeds? How many epochs should the final refit use? | `selection_plan.json`, summary and plots |
| 06 Final refit | Can the training procedure be refitted using all development rows without consulting test outcomes? | final GMM, preprocessor, neural and supervised reference checkpoints |
| 07 Historical test | How does the frozen comparison perform in 2021? Is an apparent IC difference large relative to temporal variation? | metrics, daily series, rank example and HAC sensitivity results |

`03` needs only the `01` outputs because the conventional MLP does not use cluster membership. `04` requires all three preceding stages. The code verifies completion markers and hashes. The 2021 loader requires a completed final refit; this is a safeguard against accidental access, not an access-control mechanism.

## 5. Control the experiment

All seven notebooks read `src/config.py`. Edit the fields in `ExperimentConfig` there before starting notebook 01. The current settings are:

```python
run_name: str = "full_02"
profile: str = "full"
```

`profile` selects the workload; `run_name` selects the output directory `results/<run_name>`. A name containing `full` or `smoke` has no effect on training. The results root is `ProjectPaths.results` in the same file. Each notebook prints the effective settings before starting work.

| Setting | Full profile | Smoke profile | Control in `src/config.py` |
|---|---|---|---|
| Validation folds | 2018, 2019, 2020 | 2020 only | `validation_years` declares the fixed study design; smoke uses its 2020 fold |
| Architecture seeds | 42, 123, 2026 | 42 | `seeds`; smoke uses `tuning_seed` |
| Tuning seed | 42 | 42 | `tuning_seed` |
| Dates per fold | All eligible dates | Last 25 training, 10 validation dates | Smoke only: `smoke_train_dates`, `smoke_valid_dates` |
| Maximum epochs per fit | 30 | 2 | `NeuralNetworkConfig.max_epochs`; smoke overrides with `smoke_epochs` |
| Tuning candidates | All 10 declared candidates | reference, smaller_network, lower_lr | `tuning_candidates()` |
| Neural architectures | All 4 declared models | Same models | `models` |
| HGB baseline | Enabled by default | Disabled | `include_hgb` in full mode |
| Final refit and historical test | Available after selection | Disabled | Requires `profile="full"` |

For a quick workflow check, change the same two fields to a fresh name and the smoke profile:

```python
run_name: str = "smoke_03"
profile: str = "smoke"
```

Save `src/config.py`, restart every notebook kernel (or the Colab runtime), then run notebooks 01–05 from the top with the same unchanged configuration. Do this after every configuration change. Do not assign `config.EXPERIMENT` or reload individual modules inside a running notebook: imported paths, folds and data helpers can retain earlier values. A stale-configuration check stops execution if the file or configuration objects change after import. A new experiment needs a new, unused run name; existing result directories are not renamed or converted between profiles.

Smoke runs check the workflow and do not provide evidence of model superiority. To run the full experiment, set a fresh run name and `profile="full"`, restart, and begin again at 01. With the current candidates, the full design contains 10 × 3 × 1 = **30 tuning fits** and 4 × 3 × 3 = **36 architecture-validation fits**, plus GMM and reference fits. Notebook 06 refits 4 × 3 = **12 final neural networks**, using the selected stopping budget. Available hardware affects runtime and memory. The HGB reference can be disabled before starting the full run with `include_hgb=False`. It retains the fixed Project 1 specification otherwise.

Notebook 03 writes each successful trial atomically to `tuning_trials/`. If tuning is interrupted, rerun notebook 03 from its start using the same source and run name; completed neural fits are reused. Later notebooks do not resume individual interrupted fits: rerun the incomplete notebook. A completed stage stops rather than overwriting its outputs. A changed experiment requires a new run name.

Review and write the validation discussion in notebook 05. Then set `APPROVE_FINAL_REFIT=True` in notebook 06 and run it. The final historical evaluation is notebook 07. The smoke profile cannot run 06 or 07.

## 6. Why this tuning design?

The reference MLP uses hidden widths (128, 64, 32), learning rate 0.001, dropout 0.2 and weight decay 0.0001. The nine alternatives change one factor at a time: smaller/larger widths, two lower and one higher learning rate, no/stronger dropout, and no/stronger weight decay. Batch size, ReLU, AdamW, early stopping and maximum epochs are held fixed. This is a targeted search, not an exhaustive experiment or an optimization guarantee. It cannot identify interactions that were not tested.

Select the candidate with the highest equal-fold mean daily IC after restoring that fold's minimum-MSE checkpoint. Exact ties use lower mean MSE, then candidate name. The single tuning seed limits compute but leaves optimization variability in tuning. The four architectures are then compared with three seeds and the same selected settings; they may still have different parameter counts and different early-stopping epochs.

The common configuration may not be optimal for every architecture. An equal-budget separately tuned comparison could be a secondary experiment but is not part of this archive. The same validation years are used twice, so their results are subject to model-selection optimism; this is not nested cross-validation. 2021 is a historical out-of-time benchmark, not an untouched external holdout, because it was investigated in the prior projects. Do not tune again after viewing historical test results.

## 7. Code reused from the earlier projects

- Project 1: `ProjectConfig`, `walk_forward_split`, `select_recent_dates`, `make_xy`, `build_linear_preprocessor`, `feature_missingness`, `build_model_pipeline`, `evaluate_predictions`.
- Project 2: `normalize_keys`, `CORE`, `make_preprocessor`, `fit_gmm`, `read_json`, `write_json`, `sha256`.

New code adapts the eligible supervised population, uses exact market-calendar boundaries, extracts GMM responsibilities and implements a configurable PyTorch model. Model parameters are re-estimated rather than reused from previous fitted models. The Project 2 GMM selection was informed by overlapping development years and used a sampled density-estimation population, whereas the new fold refit uses all eligible labeled training rows. Target values are not inputs to EM. The HGB reference was also developed using overlapping years; retraining eliminates direct future-parameter leakage, not prior specification selection.

## 8. Reproducibility and verified checks

Save edited notebooks before starting a run. The manifest records configuration, package versions, prior-module hashes, the feature table and audit digests, and saved notebook code cells (excluding outputs, prose and the explicit refit-approval switch). A source change after the start requires a new run. The checks detect accidental changes; they are not access controls. Reading a file's bytes to calculate a digest does not decode its test targets.

Keep data and model checkpoints outside Git. Commit `src/`, notebook source, requirements, tests and selected small report outputs if desired. The run manifest records exact source/data fingerprints rather than invented commit IDs. Keep the manifest with the final experiment outputs.

The notebooks contain no invented empirical results. The actual feature parquet and PyTorch were unavailable during preparation of this archive. The syntax checks and CPU synthetic configuration/split/GMM/evaluation tests are described in the supplied test notes. Run the tests and smoke profile in the intended environment before the full experiment.
