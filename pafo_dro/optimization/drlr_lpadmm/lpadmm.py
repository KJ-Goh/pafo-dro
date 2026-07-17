from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .beta_trust_region import solve_l2_trust_region
from .dual_certificate import InnerCertificate, fixed_lambda_certificate
from .objective import direct_inner_objective, grad_f, split_objective


@dataclass
class LPADMMState:
    beta: np.ndarray
    mu: np.ndarray
    w: np.ndarray


@dataclass
class LPADMMResult:
    beta: np.ndarray
    mu: np.ndarray
    w: np.ndarray
    beta_average: np.ndarray
    mu_average: np.ndarray
    objective: float
    iterations: int
    beta_solves: int
    primal_residual: float
    dual_residual: float
    relative_objective_change: float
    beta_kkt_residual: float
    mu_prox_residual: float
    paper_native_inner_theorem_valid: bool
    native_theorem_eta: float
    certificate: InnerCertificate
    status: str
    history: list[dict[str, float]] = field(default_factory=list)


def _soft_threshold(z: np.ndarray, tau: float) -> np.ndarray:
    return np.sign(z) * np.maximum(np.abs(z) - float(tau), 0.0)


def _mu_update(A_beta: np.ndarray, mu_old: np.ndarray, w_old: np.ndarray, b: float, rho_admm: float) -> np.ndarray:
    v = A_beta - (w_old + grad_f(mu_old)) / float(rho_admm)
    return float(b) + _soft_threshold(v - float(b), 1.0 / (2.0 * float(mu_old.size) * float(rho_admm)))


def solve_fixed_lambda_lpadmm(
    A: np.ndarray,
    lam: float,
    kappa: float,
    *,
    rho_admm_initial: float,
    penalty_growth: float,
    max_iterations: int,
    tol_primal: float,
    tol_dual: float,
    tol_objective: float,
    tol_beta_kkt: float,
    tol_mu_prox: float = 1.0e-6,
    warm_start: LPADMMState | None = None,
    theorem_mode: bool = False,
    use_average: bool = False,
) -> LPADMMResult:
    A = np.asarray(A, dtype=np.float64)
    n, d = A.shape
    lam = float(lam)
    b = lam * float(kappa)
    if warm_start is None or warm_start.beta.shape[0] != d or warm_start.mu.shape[0] != n:
        beta = np.zeros(d, dtype=np.float64)
        mu = np.zeros(n, dtype=np.float64)
        w = np.zeros(n, dtype=np.float64)
    else:
        beta = np.asarray(warm_start.beta, dtype=np.float64).copy()
        norm_beta = float(np.linalg.norm(beta))
        if norm_beta > lam and norm_beta > 0.0:
            beta *= lam / norm_beta
        mu = np.asarray(warm_start.mu, dtype=np.float64).copy()
        w = np.asarray(warm_start.w, dtype=np.float64).copy()
    rho_admm = float(rho_admm_initial)
    beta_sum = np.zeros(d, dtype=np.float64)
    mu_sum = np.zeros(n, dtype=np.float64)
    prev_obj = split_objective(A @ beta, b)
    history: list[dict[str, float]] = []
    beta_kkt = math.inf
    mu_prox = math.inf
    primal = math.inf
    dual = math.inf
    rel_obj = math.inf
    beta_solves = 0
    mu1_norm = 0.0
    for it in range(1, int(max_iterations) + 1):
        mu_prev = mu.copy()
        c = mu + w / rho_admm
        beta_result = solve_l2_trust_region(A, c, lam, tol=tol_beta_kkt)
        beta = beta_result.beta
        beta_solves += 1
        A_beta = A @ beta
        mu = _mu_update(A_beta, mu_prev, w, b, rho_admm)
        if it == 1:
            mu1_norm = float(np.linalg.norm(mu))
        residual = A_beta - mu
        w = w - rho_admm * residual
        beta_sum += beta
        mu_sum += mu
        primal = float(np.linalg.norm(residual, ord=np.inf))
        dual = float(rho_admm * np.linalg.norm(mu - mu_prev, ord=np.inf))
        obj = direct_inner_objective(A, beta, lam, kappa)
        rel_obj = abs(obj - prev_obj) / max(1.0, abs(prev_obj))
        prev_obj = obj
        beta_kkt = float(beta_result.stationarity_residual + beta_result.norm_constraint_violation)
        mu_check = _mu_update(A_beta, mu_prev, w + rho_admm * residual, b, rho_admm)
        mu_prox = float(np.linalg.norm(mu - mu_check, ord=np.inf))
        history.append({
            "iteration": float(it),
            "rho_admm": float(rho_admm),
            "objective": float(obj),
            "primal_residual": primal,
            "dual_residual": dual,
            "relative_objective_change": rel_obj,
            "beta_kkt_residual": beta_kkt,
            "mu_prox_residual": mu_prox,
        })
        if primal <= tol_primal and dual <= tol_dual and rel_obj <= tol_objective and beta_kkt <= tol_beta_kkt:
            break
        if penalty_growth != 1.0:
            rho_admm *= float(penalty_growth)
    iterations = len(history)
    beta_avg = beta_sum / max(iterations, 1)
    mu_avg = mu_sum / max(iterations, 1)
    beta_out = beta_avg if use_average else beta
    cert = fixed_lambda_certificate(A, beta_out, w, lam, kappa)
    L_f = 1.0 / (4.0 * max(n, 1))
    c_const = (float(rho_admm_initial) - 2.0 * L_f) / 4.0
    op_norm = float(np.linalg.norm(A, ord=2)) if A.size else 0.0
    native_eta = (
        0.5 * float(rho_admm_initial) * (op_norm ** 2) * (lam ** 2)
        + max(0.0, c_const) * (mu1_norm ** 2)
    ) / max(iterations, 1)
    paper_valid = bool(
        theorem_mode
        and float(penalty_growth) == 1.0
        and float(rho_admm_initial) > (math.sqrt(3.0) + 1.0) * L_f
        and beta_kkt <= tol_beta_kkt
        and mu_prox <= tol_mu_prox
        and np.all(np.isfinite(beta_out))
    )
    status = "converged" if (
        primal <= tol_primal and dual <= tol_dual and rel_obj <= tol_objective and beta_kkt <= tol_beta_kkt
    ) else "iteration_limit_reached"
    return LPADMMResult(
        beta=beta_out,
        mu=mu_avg if use_average else mu,
        w=w,
        beta_average=beta_avg,
        mu_average=mu_avg,
        objective=float(cert.primal_upper),
        iterations=iterations,
        beta_solves=beta_solves,
        primal_residual=primal,
        dual_residual=dual,
        relative_objective_change=rel_obj,
        beta_kkt_residual=beta_kkt,
        mu_prox_residual=mu_prox,
        paper_native_inner_theorem_valid=paper_valid,
        native_theorem_eta=float(native_eta),
        certificate=cert,
        status=status,
        history=history,
    )

