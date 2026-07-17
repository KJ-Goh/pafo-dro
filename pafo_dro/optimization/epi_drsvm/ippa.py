from __future__ import annotations

import time

import numpy as np

from .config import EpiDRSVMEmpiricalConfig
from .diagnostics import EpiDRSVMFitResult, accuracy
from .dual_certificate import cheap_dual_certificate
from .objective import component_subgradient, drsvm_objective, signed_design, subgradient_bound_L
from .soc_projection import project_soc, soc_feasibility_residual


def _prox_single_sample(
    z: np.ndarray,
    w: np.ndarray,
    lam: float,
    *,
    step: float,
    rho_w: float,
    kappa_label: float,
    tie_tolerance: float,
    iterations: int,
) -> tuple[np.ndarray, float, float]:
    w_center = np.asarray(w, dtype=np.float64)
    lam_center = float(lam) - float(step) * float(rho_w)
    alpha = np.full(3, 1.0 / 3.0, dtype=np.float64)
    best_w, best_lam = project_soc(w_center, lam_center)
    best_obj = np.inf
    for _ in range(max(1, int(iterations))):
        grad_w = (-alpha[0] + alpha[1]) * z
        grad_lam = -alpha[1] * float(kappa_label)
        cand_w, cand_lam = project_soc(w_center - float(step) * grad_w, lam_center - float(step) * grad_lam)
        vals = np.array([1.0 - float(np.dot(z, cand_w)), 1.0 + float(np.dot(z, cand_w)) - float(kappa_label) * cand_lam, 0.0])
        prox_obj = float(np.max(vals) + 0.5 / float(step) * (np.dot(cand_w - w_center, cand_w - w_center) + (cand_lam - lam_center) ** 2))
        if prox_obj < best_obj:
            best_obj = prox_obj
            best_w = cand_w
            best_lam = cand_lam
        active = np.flatnonzero(vals >= float(np.max(vals)) - float(tie_tolerance))
        target = np.zeros(3, dtype=np.float64)
        target[active] = 1.0 / float(active.size)
        alpha = 0.5 * alpha + 0.5 * target
    giw, gil, _ = component_subgradient(
        z,
        best_w,
        best_lam,
        rho_w=rho_w,
        kappa_label=kappa_label,
        tie_tolerance=tie_tolerance,
    )
    residual_w = (best_w - w) / float(step) + giw
    residual_l = (best_lam - lam) / float(step) + gil
    projected_w, projected_lam = project_soc(best_w - residual_w, best_lam - residual_l)
    kkt = float(np.linalg.norm(best_w - projected_w) + abs(best_lam - projected_lam))
    return best_w, best_lam, kkt


def solve_epi_ippa(
    X: np.ndarray,
    y: np.ndarray,
    *,
    rho_w: float,
    kappa_label: float,
    config: EpiDRSVMEmpiricalConfig,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
) -> EpiDRSVMFitResult:
    start = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    A = signed_design(X, y)
    n, d = X.shape
    rng = np.random.default_rng(int(config.fixed_order_seed))
    order = rng.permutation(n).astype(int)
    w = np.zeros(d, dtype=np.float64)
    lam = float(config.initial_lambda)
    w, lam = project_soc(w, lam)
    best_w = w.copy()
    best_lam = lam
    best_obj = drsvm_objective(X, y, w, lam, rho_w=rho_w, kappa_label=kappa_label)
    best_epoch = 0
    trace = []
    max_kkt = 0.0
    updates = 0
    prev_obj = best_obj
    for epoch in range(1, int(config.max_epochs) + 1):
        step = float(config.initial_step) * (float(config.step_decay) ** (epoch - 1))
        if step < float(config.min_step):
            break
        for i in order:
            w, lam, kkt = _prox_single_sample(
                A[i],
                w,
                lam,
                step=step,
                rho_w=rho_w,
                kappa_label=kappa_label,
                tie_tolerance=float(config.tie_tolerance),
                iterations=int(config.max_prox_dual_iterations),
            )
            max_kkt = max(max_kkt, float(kkt))
            updates += 1
        obj = drsvm_objective(X, y, w, lam, rho_w=rho_w, kappa_label=kappa_label)
        if obj < best_obj:
            best_obj = obj
            best_w = w.copy()
            best_lam = lam
            best_epoch = epoch
        rel = abs(obj - prev_obj) / max(1.0, abs(prev_obj))
        prev_obj = obj
        trace.append({
            "epoch": epoch,
            "step_size": step,
            "full_objective": obj,
            "best_objective": best_obj,
            "lambda": lam,
            "w_norm": float(np.linalg.norm(w)),
            "soc_slack": float(lam - np.linalg.norm(w)),
            "stationarity_residual": rel,
            "max_prox_kkt_residual": max_kkt,
        })
        if rel <= float(config.relative_objective_tolerance):
            break
    dual = cheap_dual_certificate(X, y, best_w, best_lam, rho_w=rho_w, kappa_label=kappa_label)
    total = time.perf_counter() - start
    acc = None if X_test is None or y_test is None else accuracy(X_test, y_test, best_w)
    exact = max_kkt <= float(config.prox_kkt_tolerance)
    return EpiDRSVMFitResult(
        w=best_w,
        lam=float(best_lam),
        rho_w=float(rho_w),
        kappa_label=float(kappa_label),
        method="EPI-IPPA-L2",
        runtime_training_s=float(total),
        runtime_optimization_certificate_s=0.0,
        total_runtime_s=float(total),
        accuracy=acc,
        robust_objective_upper=float(best_obj),
        dual_lower_bound_cheap=float(dual.cheap_dual_lower_bound),
        dual_lower_bound_tight=None,
        empirical_gap_bound=float(dual.empirical_gap),
        generic_rate_bound=None,
        best_epoch=int(best_epoch),
        epochs_completed=len(trace),
        sample_updates=int(updates),
        full_objective_evaluations=len(trace) + 1,
        soc_projections=int(updates),
        proximal_updates=int(updates),
        maximum_prox_kkt_residual=float(max_kkt),
        maximum_feasibility_residual=float(soc_feasibility_residual(best_w, best_lam)),
        subgradient_bound_L=float(subgradient_bound_L(X, rho_w, kappa_label)),
        paper_generic_rate_valid=False,
        paper_linear_rate_valid=False,
        a_posteriori_empirical_gap_valid=dual.feasibility_residual <= 1.0e-8,
        gao_population_certificate_valid=False,
        objective_parity_with_pafo=True,
        valid=bool(np.all(np.isfinite(best_w))),
        status="valid_same_objective_empirical" if exact else "valid_empirical",
        failure_reason=None,
        warnings=[] if exact else ["IPPA proximal exactness audit not theorem-tight; no IPPA theorem claimed", "linear_rate_assumption_unverified"],
        diagnostics={"epoch_trace": trace, "cheap_dual_feasibility_residual": dual.feasibility_residual},
    )
