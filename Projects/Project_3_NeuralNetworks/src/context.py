"""Paths, prior projects and small artifact checks. No feature or target reads."""
from pathlib import Path
import sys
import json
import hashlib
import platform
import importlib
import importlib.metadata
import re
from dataclasses import asdict
from types import ModuleType
from . import config as active_config
from .config import EXPERIMENT, REFERENCE, GMM, PATHS, tuning_candidates

_CONFIG_SOURCE_SHA256 = active_config.CONFIG_SOURCE_SHA256


def assert_runtime_config():
    """Stop stale notebook imports before they can read or write run artifacts."""
    imported = (EXPERIMENT, REFERENCE, GMM, PATHS)
    current = (active_config.EXPERIMENT, active_config.REFERENCE,
               active_config.GMM, active_config.PATHS)
    source_digest = hashlib.sha256(Path(active_config.__file__).read_bytes()).hexdigest()
    if any(old is not new for old, new in zip(imported, current)) or source_digest != _CONFIG_SOURCE_SHA256:
        raise RuntimeError(
            "Configuration changed after import. Save src/config.py, restart the kernel, "
            "and run this notebook from the top. Do not replace config.EXPERIMENT in a cell."
        )


assert_runtime_config()

ROOT = PATHS.root
P1, P2 = PATHS.project_1, PATHS.project_2
if not (P1 / "src/modeling.py").is_file() or not (P2 / "src/modeling.py").is_file():
    raise FileNotFoundError("Place Project 3 next to Project_1_SupervisedLearning and Project_2_UnsupervisedLearning.")
# P1 uses top-level imports. Load P2 under a separate namespace so its
# relative imports cannot collide with Project 3's src package.
sys.path.insert(0, str(P1 / "src"))
import config as p1_config
import features as p1_features
import modeling as p1_modeling
if "_project_2_src" not in sys.modules:
    p2_package = ModuleType("_project_2_src")
    p2_package.__path__ = [str(P2 / "src")]
    sys.modules[p2_package.__name__] = p2_package
p2_data = importlib.import_module("_project_2_src.data")
p2_modeling = importlib.import_module("_project_2_src.modeling")
io = importlib.import_module("_project_2_src.io_utils")
for mod, parent in [(p1_config, P1), (p1_features, P1), (p1_modeling, P1),
                    (p2_data, P2), (p2_modeling, P2), (io, P2)]:
    if not Path(mod.__file__).resolve().is_relative_to(parent.resolve()):
        raise RuntimeError(f"Wrong module loaded: {mod.__file__}. Restart the kernel.")

CFG = p1_config.ProjectConfig()
FEATURE_PATH = PATHS.features
AUDIT_PATH = PATHS.feature_audit
if EXPERIMENT.profile not in ("smoke", "full") or not re.fullmatch(r"[A-Za-z0-9_-]+", EXPERIMENT.run_name):
    raise ValueError("Choose a valid profile and simple run name in src/config.py.")
if EXPERIMENT.validation_years != (2018,2019,2020):
    raise ValueError("This project uses the predeclared 2018–2020 validation years.")
if len(set(EXPERIMENT.seeds)) != len(EXPERIMENT.seeds) or not EXPERIMENT.seeds:
    raise ValueError("Use distinct training seeds.")
RUN = PATHS.results / EXPERIMENT.run_name
SMOKE = EXPERIMENT.profile == "smoke"
YEARS = (2020,) if SMOKE else EXPERIMENT.validation_years
SEEDS = (EXPERIMENT.tuning_seed,) if SMOKE else EXPERIMENT.seeds
HGB = not SMOKE and EXPERIMENT.include_hgb
CANDIDATES = tuning_candidates(REFERENCE, smoke=SMOKE)


def print_run_settings():
    """Display the effective training settings, including profile reductions."""
    assert_runtime_config()
    print("Configuration file:", active_config.__file__)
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


def source_record():
    """Fingerprint exact input bytes and source files; no test outcomes are decoded."""
    paths = [FEATURE_PATH, AUDIT_PATH]
    paths += sorted((ROOT / "src").glob("*.py"))
    paths += sorted((P1 / "src").glob("*.py")) + sorted((P2 / "src").glob("*.py"))
    record = {str(p.relative_to(ROOT.parent)): io.sha256(p) for p in paths}
    # Notebook outputs and markdown change while learning; hash only saved source
    # code. The explicit local final-refit approval is normalized intentionally.
    for p in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = json.loads(p.read_text(encoding="utf-8"))
        code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"]
        if p.name == "06_final_refit.ipynb":
            code = [re.sub(r"(?m)^APPROVE_FINAL_REFIT\s*=\s*(True|False)\s*$",
                           "APPROVE_FINAL_REFIT=<approval>",cell) for cell in code]
        record[str(p.relative_to(ROOT.parent))+":code"] = hashlib.sha256(
            json.dumps(code,ensure_ascii=False).encode("utf-8")).hexdigest()
    return record


def atomic_json(path, value):
    """Use Project 2 JSON writing, then rename a finished file into place."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    io.write_json(temporary,value)
    temporary.replace(path)

def initialize():
    assert_runtime_config()
    if not FEATURE_PATH.is_file() or not AUDIT_PATH.is_file():
        raise FileNotFoundError(f"Check the corrected feature/audit pair in src/config.py: {FEATURE_PATH}, {AUDIT_PATH}")
    audit = io.read_json(AUDIT_PATH)
    if audit.get("price_features_revision") != "2026-11-06" or audit.get("price_adjustment_timing") != "previous_observation_factor_within_stock":
        raise ValueError("The audit does not identify the corrected Project 1 feature revision.")
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy","pandas","scikit-learn","torch","pyarrow","joblib")}
    record = {"protocol_version":2, "experiment":asdict(EXPERIMENT),
              "reference":asdict(REFERENCE), "gmm":asdict(GMM),
              "fold_years":list(YEARS), "seeds":list(SEEDS),
              "tuning_candidates":{name:asdict(c) for name,c in CANDIDATES.items()},
              "config_p1":asdict(CFG),"python":platform.python_version(),
              "versions":versions,"inputs":source_record()}
    # JSON canonicalization converts nested tuples to lists before comparison.
    record = json.loads(json.dumps(record,default=str))
    path = RUN / "run_manifest.json"
    if path.exists() and io.read_json(path) != record:
        raise RuntimeError("The source, input or settings changed. Choose a new run_name and rerun notebook 01.")
    if not path.exists():
        atomic_json(path, record)
    return audit

def begin(stage, requires=()):
    """Check predecessor files and stop completed runs from being overwritten."""
    audit = initialize()
    for prev in requires:
        verify(prev)
    if (RUN / f"{stage}.done.json").exists():
        raise RuntimeError(f"{stage} is already complete. Inspect its saved outputs or use a new run_name.")
    return audit

def complete(stage, files):
    assert_runtime_config()
    atomic_json(RUN / f"{stage}.done.json",
                  {str(Path(p).relative_to(RUN)):io.sha256(p) for p in files})

def verify(stage):
    assert_runtime_config()
    marker = RUN / f"{stage}.done.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Run notebook {stage} first.")
    for name, digest in io.read_json(marker).items():
        if not (RUN / name).is_file() or io.sha256(RUN / name) != digest:
            raise RuntimeError(f"Missing or changed artifact: {name}. Start a new run.")
