from __future__ import annotations

import numpy as np


def project_soc(u: np.ndarray, t: float) -> tuple[np.ndarray, float]:
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    t = float(t)
    r = float(np.linalg.norm(u))
    if r <= t:
        lam = max(t, 0.0)
        return u.copy(), lam
    if r <= -t:
        return np.zeros_like(u), 0.0
    if r == 0.0:
        lam = max(0.5 * t, 0.0)
        return np.zeros_like(u), lam
    lam = 0.5 * (r + t)
    w = (lam / r) * u
    return w, max(float(lam), 0.0)


def soc_feasibility_residual(w: np.ndarray, lam: float) -> float:
    return max(0.0, float(np.linalg.norm(w)) - float(lam), -float(lam))

