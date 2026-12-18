# Verification of revision 2

The archive was prepared without the real JPX Parquet dataset. PyTorch, PyArrow and statsmodels were not installed in the preparation environment. No training or historical test scores are reported.

## Checks completed

- All seven notebooks were parsed as notebook JSON; all Python code cells and modules passed Python syntax parsing. Cell IDs are unique within each notebook.
- Five tests in `tests/test_selection.py` passed: immutable configuration and JSON roundtrip, one-factor tuning candidates, equal-year aggregation and selected configuration reconstruction, rejection of missing/duplicate runs and incomplete IC coverage, deterministic tie-breaking.
- Four synthetic tests using the supplied Project 1 and 2 source modules passed: exact market-calendar purge, target exclusion, perfect prediction and spread behavior, GMM probabilities for unseen validation rows. PyArrow was stubbed only during the unused import in Project 2, then removed before numerical computations. There was no Parquet read.
- The new artifact protocol was checked using dummy input bytes in a temporary copy. Approval and Markdown edits did not change saved code fingerprints; a code edit changed the fingerprint. Manifest canonicalization, completed-stage protection and altered-artifact detection passed. Missing package versions were substituted only for this metadata test.
- The ZIP archive was opened and its member CRCs checked.

## Checks to run locally

With the previous projects available as siblings and dependencies installed, run `python -m unittest discover -s tests -v`. This includes the two additional PyTorch tests that could not be executed here: dynamic network output dimensions and GMM-weighted output; a small neural training and checkpoint reconstruction check. Then run the smoke profile from notebook 01 through 05. Real-data schema checks, hardware behavior, training stability, GMM convergence on the genuine data, and final evaluation remain to be verified locally. Full mode is not guaranteed to complete within a particular runtime or memory budget.
