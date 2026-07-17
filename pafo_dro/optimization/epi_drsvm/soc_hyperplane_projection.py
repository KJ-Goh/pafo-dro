from __future__ import annotations

import numpy as np

from .soc_projection import project_soc


def project_soc_hyperplane(w_center: np.ndarray, lambda_center: float, z: np.ndarray, a: float, b: float) -> tuple[np.ndarray, float, float]:
    w_center = np.asarray(w_center, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    denom = float(np.dot(z, z) + float(a) ** 2)
    if denom <= 0.0:
        w, lam = project_soc(w_center, lambda_center)
        return w, lam, 0.0
    residual = float(np.dot(z, w_center) - float(a) * float(lambda_center) - float(b))
    w_hp = w_center - residual * z / denom
    lam_hp = float(lambda_center) + residual * float(a) / denom
    w, lam = project_soc(w_hp, lam_hp)
    eq_res = abs(float(np.dot(z, w) - float(a) * lam - float(b)))
    return w, lam, eq_res

