from __future__ import annotations

import math
import time

import numpy as np

from .config import DRLREmpiricalConfig
from .diagnostics import DRLRFitResult, accuracy
from .lpadmm import LPADMMState, solve_fixed_lambda_lpadmm
from .objective import lambda_upper_bound, robust_objective, signed_design


def solve_drlr_empirical(
    X: np.ndarray,
    y: np.ndarray,
    *,
    rho_w: float,
    kappa_label: float,
    config: DRLREmpiricalConfig,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    lambda_track: float | None = None,
    reference_objective: float | None = None,
) -> DRLRFitResult:
    start = time.perf_counter()
    A = signed_design(X, y)
    upper = lambda_upper_bound(float(rho_w), lambda_track)
    cache: dict[float, tuple[float, Any]] = {}
    states: dict[float, LPADMMState] = {}
    outer_trace: list[dict[str, float]] = []

    def nearest_state(lam: float) -> LPADMMState | None:
        if not states or not config.warm_start_outer:
            return None
        key = min(states, key=lambda x: abs(float(x) - float(lam)))
        return states[key]

    def evaluate(lam: float, final: bool = False) -> tuple[float, Any]:
        lam = float(np.clip(lam, 0.0, upper))
        key = round(lam, 12)
        if not final and key in cache:
            return cache[key]
        result = solve_fixed_lambda_lpadmm(
            A,
            lam,
            kappa_label,
            rho_admm_initial=float(config.initial_admm_penalty),
            penalty_growth=float(config.penalty_growth),
            max_iterations=int(config.final_max_inner_iterations if final else config.max_inner_iterations),
            tol_primal=float(config.final_tol_primal if final else config.tol_primal),
            tol_dual=float(config.final_tol_dual if final else config.tol_dual),
            tol_objective=float(config.tol_objective),
            tol_beta_kkt=float(config.tol_beta_kkt),
            warm_start=nearest_state(lam),
            theorem_mode=False,
            use_average=False,
        )
        states[key] = LPADMMState(result.beta, result.mu, result.w)
        value = float(rho_w) * lam + float(result.objective)
        if not final:
            cache[key] = (value, result)
        outer_trace.append({"lambda": lam, "value": value, "inner_iterations": float(result.iterations)})
        return value, result

    if upper == 0.0:
        final_value, final_result = evaluate(0.0, final=True)
    else:
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        a, b = 0.0, upper
        x1 = b - gr * (b - a)
        x2 = a + gr * (b - a)
        f1, _ = evaluate(x1)
        f2, _ = evaluate(x2)
        evaluations = 2
        while (b - a) > float(config.outer_lambda_tolerance) and evaluations < int(config.outer_max_evaluations):
            if f1 <= f2:
                b = x2
                x2, f2 = x1, f1
                x1 = b - gr * (b - a)
                f1, _ = evaluate(x1)
            else:
                a = x1
                x1, f1 = x2, f2
                x2 = a + gr * (b - a)
                f2, _ = evaluate(x2)
            evaluations += 1
        lam_star = 0.5 * (a + b)
        final_value, final_result = evaluate(lam_star, final=True)
    beta = np.asarray(final_result.beta, dtype=np.float64)
    acc = None if X_test is None or y_test is None else accuracy(X_test, y_test, beta)
    runtime = time.perf_counter() - start
    objective_upper = robust_objective(A, beta, final_result.certificate.lambda_value, kappa_label, rho_w)
    gap = None if reference_objective is None else float(objective_upper - float(reference_objective))
    return DRLRFitResult(
        beta=beta,
        lambda_opt=float(final_result.certificate.lambda_value),
        radius=float(rho_w),
        kappa_label=float(kappa_label),
        robust_objective_upper=float(objective_upper),
        robust_objective_lower=None,
        certified_full_gap=None,
        runtime_training_s=float(runtime),
        runtime_optimization_certificate_s=0.0,
        total_runtime_s=float(runtime),
        accuracy=acc,
        outer_evaluations=len(cache) + 1,
        inner_iterations=int(sum(r.iterations for _, r in cache.values()) + final_result.iterations),
        beta_solves=int(sum(r.beta_solves for _, r in cache.values()) + final_result.beta_solves),
        final_primal_residual=float(final_result.primal_residual),
        final_dual_residual=float(final_result.dual_residual),
        final_beta_kkt_residual=float(final_result.beta_kkt_residual),
        paper_native_inner_theorem_valid=False,
        full_empirical_gap_certificate_valid=False,
        population_certificate_status="not_requested",
        objective_parity_with_pafo=True,
        valid=bool(np.all(np.isfinite(beta))),
        status="valid_same_objective_empirical" if np.all(np.isfinite(beta)) else "nonfinite_iterate",
        failure_reason=None,
        warnings=[],
        diagnostics={
            "mode": "adaptive_empirical",
            "lambda_upper": float(upper),
            "reference_objective": reference_objective,
            "objective_gap": gap,
            "outer_trace": outer_trace,
            "feature_transport_norm": "l2",
            "parameter_dual_norm": "l2",
        },
    )

