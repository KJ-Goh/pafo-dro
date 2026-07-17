from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conjugate import psi_conjugate
from .objective import direct_inner_objective


@dataclass(frozen=True)
class InnerCertificate:
    lambda_value: float
    primal_upper: float
    dual_lower: float
    gap: float
    dual_projection_max_violation: float
    beta_norm: float


def fixed_lambda_certificate(
    A: np.ndarray,
    beta: np.ndarray,
    w_dual: np.ndarray,
    lam: float,
    kappa: float,
) -> InnerCertificate:
    A = np.asarray(A, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64).reshape(-1)
    w_dual = np.asarray(w_dual, dtype=np.float64).reshape(-1)
    n = A.shape[0]
    b = float(lam) * float(kappa)
    beta_norm = float(np.linalg.norm(beta))
    if beta_norm > float(lam) + 1.0e-8:
        beta = beta * (float(lam) / max(beta_norm, 1.0e-12))
        beta_norm = float(np.linalg.norm(beta))
    primal = direct_inner_objective(A, beta, float(lam), float(kappa))
    candidates = []
    s_raw = -float(n) * w_dual
    violation = float(max(0.0, np.max(np.abs(s_raw)) - 1.0)) if s_raw.size else 0.0
    candidates.append(np.clip(s_raw, -1.0, 1.0))
    mu = A @ beta
    left_grad = -1.0 / (1.0 + np.exp(mu))
    right_grad = 1.0 / (1.0 + np.exp(-mu))
    candidates.append(np.where(mu > b, right_grad, left_grad))
    dual_values = []
    for s in candidates:
        w_feasible = -s / float(n)
        conj = psi_conjugate(s, b)
        dual_values.append(-float(lam) * float(np.linalg.norm(A.T @ w_feasible)) - float(np.mean(conj)))
    dual = float(max(dual_values))
    gap = max(0.0, float(primal - dual))
    return InnerCertificate(
        lambda_value=float(lam),
        primal_upper=float(primal),
        dual_lower=float(dual),
        gap=gap,
        dual_projection_max_violation=violation,
        beta_norm=beta_norm,
    )
