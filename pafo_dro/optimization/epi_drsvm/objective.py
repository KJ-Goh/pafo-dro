from __future__ import annotations

import numpy as np

from .soc_projection import soc_feasibility_residual


def signed_design(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if set(np.unique(y)).difference({-1.0, 1.0}):
        raise ValueError("EPI-DRSVM requires labels encoded as {-1,+1}.")
    return X * y[:, None]


def drsvm_slack_values(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, kappa_label: float) -> np.ndarray:
    margin = np.asarray(y, dtype=np.float64).reshape(-1) * (np.asarray(X, dtype=np.float64) @ np.asarray(w, dtype=np.float64))
    clean = 1.0 - margin
    flip = 1.0 + margin - float(kappa_label) * float(lam)
    return np.maximum(0.0, np.maximum(clean, flip))


def drsvm_objective(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    lam: float,
    *,
    rho_w: float,
    kappa_label: float,
    ridge_c: float = 0.0,
    feasibility_tolerance: float = 1.0e-7,
) -> float:
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    if soc_feasibility_residual(w, float(lam)) > float(feasibility_tolerance):
        raise ValueError("EPI-DRSVM objective received infeasible SOC iterate.")
    return float(float(rho_w) * float(lam) + np.mean(drsvm_slack_values(X, y, w, lam, kappa_label)) + 0.5 * float(ridge_c) * float(np.dot(w, w)))


def component_values(z: np.ndarray, w: np.ndarray, lam: float, kappa_label: float) -> np.ndarray:
    zw = float(np.dot(z, w))
    return np.array([1.0 - zw, 1.0 + zw - float(kappa_label) * float(lam), 0.0], dtype=np.float64)


def component_subgradient(
    z: np.ndarray,
    w: np.ndarray,
    lam: float,
    *,
    rho_w: float,
    kappa_label: float,
    tie_tolerance: float,
    ridge_c: float = 0.0,
) -> tuple[np.ndarray, float, int]:
    vals = component_values(z, w, lam, kappa_label)
    maxv = float(np.max(vals))
    active = np.flatnonzero(vals >= maxv - float(tie_tolerance))
    d = z.size
    grads_w = []
    grads_lam = []
    for idx in active:
        if idx == 0:
            grads_w.append(-z)
            grads_lam.append(float(rho_w))
        elif idx == 1:
            grads_w.append(z)
            grads_lam.append(float(rho_w) - float(kappa_label))
        else:
            grads_w.append(np.zeros(d, dtype=np.float64))
            grads_lam.append(float(rho_w))
    gw = np.mean(np.vstack(grads_w), axis=0) + float(ridge_c) * np.asarray(w, dtype=np.float64)
    gl = float(np.mean(grads_lam))
    return gw, gl, int(active.size)


def subgradient_bound_L(X: np.ndarray, rho_w: float, kappa_label: float) -> float:
    norms = np.linalg.norm(np.asarray(X, dtype=np.float64), axis=1)
    return float(np.max(np.maximum.reduce([
        np.sqrt(norms * norms + float(rho_w) ** 2),
        np.sqrt(norms * norms + (float(rho_w) - float(kappa_label)) ** 2),
        np.full_like(norms, abs(float(rho_w))),
    ])))

