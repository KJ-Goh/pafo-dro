from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from types import ModuleType


KERNEL_MODULES = {
    "svm": "pafo_dro.kernels.svm",
    "logistic": "pafo_dro.kernels.logistic",
    "eps_regression": "pafo_dro.kernels.eps_regression",
    "huber_regression": "pafo_dro.kernels.huber_regression",
}


@lru_cache(maxsize=None)
def load_kernel(model_key: str) -> ModuleType:
    try:
        module_name = KERNEL_MODULES[model_key]
    except KeyError as exc:
        raise ValueError(f"Unknown model key: {model_key}") from exc

    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import packaged kernel: {module_name}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
