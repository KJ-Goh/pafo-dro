from __future__ import annotations

import numpy as np


def ramp_values(scores: np.ndarray, tau: float, gamma: float) -> np.ndarray:
    if float(gamma) <= 0.0:
        raise ValueError("ramp gamma must be positive.")
    s = np.asarray(scores, dtype=np.float64)
    lower = float(tau) - float(gamma)
    out = (s - lower) / float(gamma)
    return np.clip(out, 0.0, 1.0)


def ramp_lipschitz(gamma: float) -> float:
    if float(gamma) <= 0.0:
        raise ValueError("ramp gamma must be positive.")
    return 1.0 / float(gamma)
