from __future__ import annotations

import hashlib
import time

import numpy as np

from .config import EpiDRSVMEmpiricalConfig, EpiDRSVMTheoremConfig
from .diagnostics import EpiDRSVMFitResult, accuracy
from .dual_certificate import cheap_dual_certificate
from .objective import component_subgradient, drsvm_objective, signed_design, subgradient_bound_L
from .soc_projection import project_soc, soc_feasibility_residual
from .theorem_bound import generic_rate_bound


def _fixed_order(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.permutation(n).astype(int)


def _project_theorem_domain(
    w: np.ndarray,
    lam: float,
    w_radius: float | None,
    lambda_cap: float | None,
) -> tuple[np.ndarray, float]:
    w, lam = project_soc(w, lam)
    r = float(np.linalg.norm(w))
    B = float(w_radius) if w_radius is not None else float("inf")
    L = float(lambda_cap) if lambda_cap is not None else float("inf")
    if np.isfinite(B) or np.isfinite(L):
        upper_s = min(B, L)
        candidates = []
        candidates.append((min(max(r, 0.0), upper_s), min(max(lam, min(max(r, 0.0), upper_s)), L)))
        s_diag = min(max(0.5 * (r + lam), 0.0), upper_s)
        candidates.append((s_diag, s_diag))
        if np.isfinite(B) and B <= L:
            candidates.append((B, min(max(lam, B), L)))
        if np.isfinite(L):
            candidates.append((min(max(r, 0.0), upper_s), L))
        candidates.append((0.0, min(max(lam, 0.0), L)))
        candidates.extend([(0.0, 0.0), (upper_s, upper_s)])
        s, t = min(candidates, key=lambda st: (st[0] - r) ** 2 + (st[1] - lam) ** 2)
        if r > 0.0:
            w = w * (s / r)
        else:
            w = np.zeros_like(w)
        lam = float(t)
    return w, lam


def solve_epi_isg(
    X: np.ndarray,
    y: np.ndarray,
    *,
    rho_w: float,
    kappa_label: float,
    config: EpiDRSVMEmpiricalConfig | EpiDRSVMTheoremConfig,
    theorem_mode: bool,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    w_radius: float | None = None,
    lambda_cap: float | None = None,
) -> EpiDRSVMFitResult:
    start = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    A = signed_design(X, y)
    n, d = X.shape
    order = _fixed_order(n, config.fixed_order_seed)
    order_hash = hashlib.sha256(order.astype(np.int64).tobytes()).hexdigest()
    if theorem_mode:
        K = int(config.epoch_budget)
        L = subgradient_bound_L(X, rho_w, kappa_label)
        rate, gamma = generic_rate_bound(rho_w, L, K, None if config.optimize_gamma_from_bound else config.gamma)
        step_for_epoch = lambda epoch: gamma / (n * np.sqrt(epoch))
        batch_size = 1
    else:
        K = int(config.max_epochs)
        L = subgradient_bound_L(X, rho_w, kappa_label)
        rate = None
        gamma = None
        step_for_epoch = lambda epoch: float(config.initial_step) * (float(config.step_decay) ** (epoch - 1))
        batch_size = max(1, int(config.batch_size))
    w = np.zeros(d, dtype=np.float64)
    lam = float(getattr(config, "initial_lambda", 1.0))
    w, lam = _project_theorem_domain(w, lam, w_radius if theorem_mode else None, lambda_cap if theorem_mode else None)
    best_w = w.copy()
    best_lam = lam
    best_obj = drsvm_objective(X, y, w, lam, rho_w=rho_w, kappa_label=kappa_label)
    best_epoch = 0
    trace = []
    sample_updates = 0
    soc_projections = 0
    prev_obj = best_obj
    for epoch in range(1, K + 1):
        step = float(step_for_epoch(epoch))
        if not theorem_mode and step < float(config.min_step):
            break
        for start_idx in range(0, n, batch_size):
            idx = order[start_idx:start_idx + batch_size]
            gw = np.zeros(d, dtype=np.float64)
            gl = 0.0
            for i in idx:
                giw, gil, _ = component_subgradient(
                    A[i],
                    w,
                    lam,
                    rho_w=rho_w,
                    kappa_label=kappa_label,
                    tie_tolerance=float(config.tie_tolerance),
                )
                gw += giw
                gl += gil
            gw /= float(idx.size)
            gl /= float(idx.size)
            w, lam = _project_theorem_domain(w - step * gw, lam - step * gl, w_radius if theorem_mode else None, lambda_cap if theorem_mode else None)
            sample_updates += int(idx.size)
            soc_projections += 1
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
            "generic_rate_bound": rate if rate is not None else np.nan,
        })
        if not theorem_mode and rel <= float(config.relative_objective_tolerance):
            break
    dual = cheap_dual_certificate(X, y, best_w, best_lam, rho_w=rho_w, kappa_label=kappa_label)
    total = time.perf_counter() - start
    acc = None if X_test is None or y_test is None else accuracy(X_test, y_test, best_w)
    generic_valid = bool(theorem_mode and batch_size == 1)
    return EpiDRSVMFitResult(
        w=best_w,
        lam=float(best_lam),
        rho_w=float(rho_w),
        kappa_label=float(kappa_label),
        method="EPI-ISG-L2-THEOREM" if theorem_mode else "EPI-MISG-L2",
        runtime_training_s=float(total),
        runtime_optimization_certificate_s=0.0,
        total_runtime_s=float(total),
        accuracy=acc,
        robust_objective_upper=float(best_obj),
        dual_lower_bound_cheap=float(dual.cheap_dual_lower_bound),
        dual_lower_bound_tight=None,
        empirical_gap_bound=float(dual.empirical_gap),
        generic_rate_bound=float(rate) if rate is not None else None,
        best_epoch=int(best_epoch),
        epochs_completed=len(trace),
        sample_updates=int(sample_updates),
        full_objective_evaluations=len(trace) + 1,
        soc_projections=int(soc_projections),
        proximal_updates=0,
        maximum_prox_kkt_residual=None,
        maximum_feasibility_residual=float(soc_feasibility_residual(best_w, best_lam)),
        subgradient_bound_L=float(L),
        paper_generic_rate_valid=generic_valid,
        paper_linear_rate_valid=False,
        a_posteriori_empirical_gap_valid=dual.feasibility_residual <= 1.0e-8,
        gao_population_certificate_valid=False,
        objective_parity_with_pafo=True,
        valid=bool(np.all(np.isfinite(best_w))),
        status="valid_generic_rate" if theorem_mode else "valid_same_objective_empirical",
        failure_reason=None,
        warnings=["linear_rate_assumption_unverified"],
        diagnostics={"epoch_trace": trace, "fixed_order_hash": order_hash, "cheap_dual_feasibility_residual": dual.feasibility_residual},
    )
