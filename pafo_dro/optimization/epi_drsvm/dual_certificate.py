from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .objective import component_values, drsvm_objective, signed_design


@dataclass(frozen=True)
class EpiDualCertificate:
    cheap_dual_lower_bound: float
    feasibility_residual: float
    tau: float
    primal_upper: float
    empirical_gap: float


def cheap_dual_certificate(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    lam: float,
    *,
    rho_w: float,
    kappa_label: float,
    tie_tolerance: float = 1.0e-10,
) -> EpiDualCertificate:
    A = signed_design(X, y)
    alpha1 = np.zeros(A.shape[0], dtype=np.float64)
    alpha2 = np.zeros(A.shape[0], dtype=np.float64)
    for i, z in enumerate(A):
        vals = component_values(z, w, lam, kappa_label)
        maxv = float(np.max(vals))
        active = np.flatnonzero(vals >= maxv - float(tie_tolerance))
        weight = 1.0 / float(active.size)
        if 0 in active:
            alpha1[i] += weight
        if 1 in active:
            alpha2[i] += weight
    g0 = np.mean((alpha2 - alpha1)[:, None] * A, axis=0)
    a2 = float(np.mean(alpha2))
    a12 = float(np.mean(alpha1 + alpha2))
    denom = float(np.linalg.norm(g0) + float(kappa_label) * a2)
    tau = 1.0 if denom <= 0.0 else min(1.0, float(rho_w) / denom)
    for _ in range(20):
        lhs = tau * float(np.linalg.norm(g0))
        rhs = float(rho_w) - float(kappa_label) * tau * a2
        if rhs >= -1.0e-12 and lhs <= rhs + 1.0e-12:
            break
        tau *= 0.999
    lower = float(tau * a12)
    lhs = tau * float(np.linalg.norm(g0))
    rhs = float(rho_w) - float(kappa_label) * tau * a2
    residual = max(0.0, lhs - rhs, -rhs)
    primal = drsvm_objective(X, y, w, lam, rho_w=rho_w, kappa_label=kappa_label)
    return EpiDualCertificate(
        cheap_dual_lower_bound=lower,
        feasibility_residual=float(residual),
        tau=float(tau),
        primal_upper=float(primal),
        empirical_gap=max(0.0, float(primal - lower)),
    )

