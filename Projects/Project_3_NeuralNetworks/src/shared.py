"""Import the reusable Project 1 and 2 functions without running experiments."""
import importlib
from pathlib import Path
import sys
from types import ModuleType

from .config import P1, P2

if not (P1 / "src/modeling.py").is_file() or not (P2 / "src/modeling.py").is_file():
    raise FileNotFoundError("Place Project 3 next to Project_1_SupervisedLearning and Project_2_UnsupervisedLearning.")

# Project 1 uses top-level imports; Project 2 uses relative package imports.
if str(P1 / "src") not in sys.path:
    sys.path.insert(0, str(P1 / "src"))
p1_config = importlib.import_module("config")
p1_features = importlib.import_module("features")
p1_modeling = importlib.import_module("modeling")
if "_project_2_src" not in sys.modules:
    package = ModuleType("_project_2_src")
    package.__path__ = [str(P2 / "src")]
    sys.modules[package.__name__] = package
p2_data = importlib.import_module("_project_2_src.data")
p2_modeling = importlib.import_module("_project_2_src.modeling")
io = importlib.import_module("_project_2_src.io_utils")

for module, parent in [(p1_config, P1), (p1_features, P1), (p1_modeling, P1),
                       (p2_data, P2), (p2_modeling, P2), (io, P2)]:
    if not Path(module.__file__).resolve().is_relative_to(parent.resolve()):
        raise RuntimeError(f"Wrong module loaded: {module.__file__}. Restart the kernel.")

CFG = p1_config.ProjectConfig()
