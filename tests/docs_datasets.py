"""Load the User Manual's example-dataset generators from ``docs/datasets/``.

The generators are standalone scripts (users run them directly), not a
package, so they are loaded by path. Each one is loaded once and cached in
``sys.modules`` so every test module shares the same constants.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

DATASETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "datasets"
DOMAINS = ("fitting", "xrd", "cv", "raman", "iv")


def load_generator(domain: str) -> ModuleType:
    name = f"gnovi_docs_datasets_{domain}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, DATASETS_DIR / domain / "generate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
