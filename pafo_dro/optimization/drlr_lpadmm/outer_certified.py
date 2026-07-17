from __future__ import annotations

import heapq
import math
import time

import numpy as np

from .config import DRLRTheoremConfig
from .diagnostics import DRLRFitResult, accuracy
from .lpadmm import solve_fixed_lambda_lpadmm
from .objective import lambda_upper_bound, robust_objective, signed_design


def solve_drlr_certified(
    X: np.ndarray,
    y: np.ndarray,
    *,
    rho_w: float,
    kappa_label: float,
    config: DRLRTheoremConfig,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    lambda_track: float | None = None,
) -> DRLRFitResult:
    start = time.perf_counter()
    A = signed_design(X, y)
    n = A.shape[0]
    upper = lambda_upper_bound(float(rho_w), lambda_track)
    L_f = 1.0 / (4.0 * max(n, 1))
    rho_admm = float(config.admm_penalty) if config.admm_penalty is not None else float(config.admm_penalty_scale) * (math.sqrt(3.0) + 1.0) * L_f
    R_x = float(np.max(np.linalg.norm(X, axis=1))) if X.size else 0.0
    G_lambda = float(rho_w) + 2.0 * R_x + float(kappa_label)
    evals: dict[float, tuple[float, float, Any]] = {}
    interval_trace: list[dict[str, float]] = []
    inner_trace: list[dict[str, float]] = []

    def evaluate(lam: float) -> tuple[float, float, Any]:
        lam = float(np.clip(lam, 0.0, upper))
        key = round(lam, 12)
        if key in evals:
            return evals[key]
        if lam == 0.0:
            beta = np.zeros(A.shape[1], dtype=np.float64)
            q = math.log(2.0)
            result = solve_fixed_lambda_lpadmm(
                A,
                lam,
                kappa_label,
                rho_admm_initial=rho_admm,
                penalty_growth=1.0,
                max_iterations=1,
                tol_primal=1.0,
                tol_dual=1.0,
                tol_objective=1.0,
                tol_beta_kkt=1.0,
                tol_mu_prox=float(config.tol_mu_prox),
                theorem_mode=True,
                use_average=bool(config.use_paper_native_average),
            )
            result.beta = beta
            L = float(rho_w) * lam + q
            U = L
        else:
            result = solve_fixed_lambda_lpadmm(
                A,
                lam,
                kappa_label,
                rho_admm_initial=rho_admm,
                penalty_growth=1.0,
                max_iterations=int(config.max_inner_iterations),
                tol_primal=float(config.tol_primal),
                tol_dual=float(config.tol_dual),
                tol_objective=float(config.tol_objective),
                tol_beta_kkt=float(config.tol_beta_kkt),
                tol_mu_prox=float(config.tol_mu_prox),
                theorem_mode=True,
                use_average=bool(config.use_paper_native_average),
            )
            L = float(rho_w) * lam + float(result.certificate.dual_lower)
            U = float(rho_w) * lam + float(result.certificate.primal_upper)
        evals[key] = (L, U, result)
        inner_trace.append({
            "lambda": lam,
            "lower": L,
            "upper": U,
            "gap": max(0.0, U - L),
            "iterations": float(result.iterations),
            "paper_native_inner_theorem_valid": float(bool(result.paper_native_inner_theorem_valid)),
        })
        return evals[key]

    evaluate(0.0)
    L_upper, U_upper, res_upper = evaluate(upper)
    best_lam = upper
    best_U = U_upper
    best_result = res_upper
    heap: list[tuple[float, float, float, float]] = []

    def add_interval(a: float, b: float) -> None:
        m = 0.5 * (a + b)
        Lm, Um, result = evaluate(m)
        lb = max(0.0, Lm - G_lambda * 0.5 * (b - a))
        heapq.heappush(heap, (lb, a, b, m))
        nonlocal_best[0] = min(nonlocal_best[0], Um)
        interval_trace.append({"a": a, "b": b, "mid": m, "interval_lower": lb, "mid_lower": Lm, "mid_upper": Um})
        nonlocal_best_result[0] = (m, result) if Um <= nonlocal_best[0] + 1.0e-15 else nonlocal_best_result[0]

    nonlocal_best = [best_U]
    nonlocal_best_result = [(best_lam, best_result)]
    if upper > 0.0:
        add_interval(0.0, upper)
    while heap and len(interval_trace) < int(config.max_outer_intervals):
        current_lb = heap[0][0]
        if nonlocal_best[0] - current_lb <= float(config.target_full_gap):
            break
        _, a, b, _ = heapq.heappop(heap)
        m = 0.5 * (a + b)
        add_interval(a, m)
        add_interval(m, b)
    L_full = max(0.0, heap[0][0] if heap else min(v[0] for v in evals.values()))
    U_full = float(nonlocal_best[0])
    best_lam, best_result = nonlocal_best_result[0]
    beta = np.asarray(best_result.beta, dtype=np.float64)
    objective_upper = robust_objective(A, beta, best_lam, kappa_label, rho_w)
    U_full = min(U_full, objective_upper)
    full_gap = max(0.0, float(U_full - L_full))
    acc = None if X_test is None or y_test is None else accuracy(X_test, y_test, beta)
    runtime = time.perf_counter() - start
    return DRLRFitResult(
        beta=beta,
        lambda_opt=float(best_lam),
        radius=float(rho_w),
        kappa_label=float(kappa_label),
        robust_objective_upper=float(U_full),
        robust_objective_lower=float(L_full),
        certified_full_gap=float(full_gap),
        runtime_training_s=0.0,
        runtime_optimization_certificate_s=float(runtime),
        total_runtime_s=float(runtime),
        accuracy=acc,
        outer_evaluations=len(evals),
        inner_iterations=int(sum(v[2].iterations for v in evals.values())),
        beta_solves=int(sum(v[2].beta_solves for v in evals.values())),
        final_primal_residual=float(best_result.primal_residual),
        final_dual_residual=float(best_result.dual_residual),
        final_beta_kkt_residual=float(best_result.beta_kkt_residual),
        paper_native_inner_theorem_valid=bool(best_result.paper_native_inner_theorem_valid),
        full_empirical_gap_certificate_valid=bool(full_gap <= float(config.target_full_gap)),
        population_certificate_status="not_requested",
        objective_parity_with_pafo=True,
        valid=bool(np.all(np.isfinite(beta))),
        status="valid_full_optimization_certificate" if full_gap <= float(config.target_full_gap) else "outer_certificate_budget_exhausted",
        failure_reason=None if full_gap <= float(config.target_full_gap) else "outer branch-and-bound budget exhausted before target_full_gap",
        warnings=[],
        diagnostics={
            "mode": "fixed_penalty_theorem",
            "rho_admm": float(rho_admm),
            "rho_admm_min_theorem": float((math.sqrt(3.0) + 1.0) * L_f),
            "lambda_upper": float(upper),
            "G_lambda": float(G_lambda),
            "outer_interval_trace": interval_trace,
            "inner_gap_trace": inner_trace,
            "feature_transport_norm": "l2",
            "parameter_dual_norm": "l2",
        },
    )
