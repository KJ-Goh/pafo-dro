from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BetaSolveResult:
    beta: np.ndarray
    stationarity_residual: float
    norm_constraint_violation: float
    linear_system_residual: float
    secular_equation_residual: float
    active_constraint: bool
    backend: str


def solve_l2_trust_region(A: np.ndarray, c: np.ndarray, lam: float, tol: float = 1.0e-8) -> BetaSolveResult:
    A = np.asarray(A, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64).reshape(-1)
    lam = float(lam)
    if lam < 0.0:
        raise ValueError("lambda must be nonnegative.")
    d = A.shape[1]
    if lam == 0.0:
        beta = np.zeros(d, dtype=np.float64)
        grad = A.T @ (A @ beta - c)
        return BetaSolveResult(beta, float(np.linalg.norm(grad)), 0.0, 0.0, 0.0, True, "dense_cholesky")

    gram = A.T @ A
    rhs = A.T @ c
    beta_ls, *_ = np.linalg.lstsq(A, c, rcond=None)
    beta_ls = np.asarray(beta_ls, dtype=np.float64).reshape(-1)
    if float(np.linalg.norm(beta_ls)) <= lam + float(tol):
        grad = gram @ beta_ls - rhs
        return BetaSolveResult(
            beta_ls,
            float(np.linalg.norm(grad)),
            max(0.0, float(np.linalg.norm(beta_ls)) - lam),
            float(np.linalg.norm(grad)),
            max(0.0, float(np.linalg.norm(beta_ls)) - lam),
            False,
            "dense_cholesky",
        )

    def beta_eta(eta: float) -> np.ndarray:
        return np.linalg.solve(gram + float(eta) * np.eye(d), rhs)

    lo = 0.0
    hi = 1.0
    while float(np.linalg.norm(beta_eta(hi))) > lam:
        hi *= 2.0
        if hi > 1.0e12:
            raise RuntimeError("failed to bracket trust-region secular root.")
    beta = beta_eta(hi)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        cand = beta_eta(mid)
        if float(np.linalg.norm(cand)) > lam:
            lo = mid
        else:
            hi = mid
            beta = cand
        if hi - lo <= max(float(tol), 1.0e-12) * max(1.0, hi):
            break
    eta = hi
    lin_res = (gram + eta * np.eye(d)) @ beta - rhs
    norm_beta = float(np.linalg.norm(beta))
    return BetaSolveResult(
        beta=np.asarray(beta, dtype=np.float64),
        stationarity_residual=float(np.linalg.norm(lin_res)),
        norm_constraint_violation=max(0.0, norm_beta - lam),
        linear_system_residual=float(np.linalg.norm(lin_res)),
        secular_equation_residual=abs(norm_beta - lam),
        active_constraint=True,
        backend="dense_cholesky",
    )

