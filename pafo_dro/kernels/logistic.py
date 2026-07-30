
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import cvxpy as cp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pafo_dro.methods.proximal_bundle import (
    CallbackBundleTask,
    ProximalBundleConfig,
    SelectedObjectiveEvaluation,
    solve_selected_with_proximal_bundle,
)

from .gradient_shock import (
    adaptive_shock_fraction,
    apply_engineering_batch_caps,
    certified_safe_prefix_cap,
    projected_gradient_residual,
    residual_budget_batch_cap,
    selected_history_shock_bound,
    selected_history_worst_case_shock,
    shock_batch_cap,
    soc_oracle_residual,
    stationarity_shock,
    worst_case_stationarity_shock,
)


def softplus_np(z: np.ndarray | float) -> np.ndarray | float:
    z_arr = np.asarray(z)
    out = np.logaddexp(0.0, z_arr)
    if np.isscalar(z):
        return float(out)
    return out


def sigmoid_np(z: np.ndarray | float) -> np.ndarray | float:
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos = z_arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    if np.isscalar(z):
        return float(out)
    return out


def logistic_dro_slack_all(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, kappa: float) -> np.ndarray:
    m = y * (X @ w)
    clean = np.logaddexp(0.0, -m)
    robust = np.logaddexp(0.0, m) - kappa * float(lam)
    return np.maximum(clean, robust)


def logistic_dro_objective(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, kappa: float, rho: float) -> float:
    return float(rho * float(lam) + np.mean(logistic_dro_slack_all(X, y, w, lam, kappa)))


def logistic_weighted_dro_objective(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    w: np.ndarray,
    lam: float,
    kappa: float,
    rho: float,
) -> float:
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / max(float(np.sum(weights)), 1e-12)
    return float(rho * float(lam) + weights @ logistic_dro_slack_all(X, y, w, lam, kappa))


def standard_logloss(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    m = y * (X @ w)
    return float(np.mean(np.logaddexp(0.0, -m)))


def predict_sign(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    scores = X @ w
    out = np.sign(scores)
    out[out == 0] = 1.0
    return out


def accuracy(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    return float(np.mean(predict_sign(X, w) == y))


def robust_branch_fraction(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, kappa: float) -> float:
    m = y * (X @ w)
    clean = np.logaddexp(0.0, -m)
    robust = np.logaddexp(0.0, m) - kappa * float(lam)
    return float(np.mean(robust > clean))


def logistic_active_score_all(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    lam: float,
    kappa: float,
    mode: str = "branch_grad",
) -> np.ndarray:
    mode = (mode or "branch_grad").lower()
    m = y * (X @ w)
    clean = np.logaddexp(0.0, -m)
    robust = np.logaddexp(0.0, m) - kappa * float(lam)
    slack = np.maximum(clean, robust)

    if mode in ("slack", "loss", "h", "original"):
        return slack

    xnorm = np.linalg.norm(X, axis=1)
    clean_g = sigmoid_np(-m) * xnorm


    robust_g_w = sigmoid_np(m) * xnorm
    robust_g = np.sqrt(robust_g_w * robust_g_w + float(kappa) ** 2)

    if mode == "clean_grad":
        return clean_g
    if mode == "max_grad":
        return np.maximum(clean_g, robust_g)
    if mode == "branch_grad":
        return np.where(robust > clean, robust_g, clean_g)
    if mode == "hybrid":
        return np.where(robust > clean, robust_g, clean_g) * np.log1p(slack)

    raise ValueError(f"Unknown logistic active score mode: {mode}")


def margin_violation_fraction(X: np.ndarray, y: np.ndarray, w: np.ndarray, threshold: float = 1.0) -> float:
    m = y * (X @ w)
    return float(np.mean(m < threshold))


def logistic_margin_fraction(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    threshold: float = 1.0,
) -> float:
    return margin_violation_fraction(X, y, w, threshold=threshold)


@dataclass
class TimerStats:
    total_time: float = 0.0
    construct_time: float = 0.0
    anchor_time: float = 0.0
    layer_time: float = 0.0
    solve_time: float = 0.0
    score_time: float = 0.0
    select_time: float = 0.0
    polish_time: float = 0.0
    ray_time: float = 0.0
    active_time: float = 0.0
    ray_alpha: float = float("nan")
    ray_lam: float = float("nan")
    outer_iters: int = 0
    solve_calls: int = 0
    avg_batch: float = 0.0
    median_trust_ratio: float = float("nan")
    solver: str = ""
    steps: int = 0


def _try_cvxpy_solve(prob: cp.Problem, solver_preference: str = "MOSEK", verbose: bool = False) -> str:
    pref = (solver_preference or "MOSEK").upper()
    candidates: list[str] = []
    if pref == "MOSEK":
        candidates = ["MOSEK", "CLARABEL", "ECOS", "SCS"]
    elif pref == "CLARABEL":
        candidates = ["CLARABEL", "MOSEK", "ECOS", "SCS"]
    elif pref == "ECOS":
        candidates = ["ECOS", "MOSEK", "CLARABEL", "SCS"]
    else:
        candidates = [pref, "MOSEK", "CLARABEL", "ECOS", "SCS"]

    installed = set(cp.installed_solvers())
    last_err: Optional[Exception] = None
    for solver in candidates:
        if solver not in installed:
            continue
        try:
            if solver == "MOSEK":
                prob.solve(solver=cp.MOSEK, verbose=verbose)
            elif solver == "CLARABEL":
                prob.solve(solver=cp.CLARABEL, verbose=verbose)
            elif solver == "ECOS":
                prob.solve(solver=cp.ECOS, verbose=verbose)
            elif solver == "SCS":
                prob.solve(solver=cp.SCS, verbose=verbose, max_iters=20_000, eps=1e-4)
            else:
                prob.solve(solver=solver, verbose=verbose)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return solver
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"All CVXPy solvers failed. Last error: {last_err}")


def solve_full_cvxpy(
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    solver_preference: str = "MOSEK",
    verbose: bool = False,
    w_radius: float | None = None,
    lambda_cap: float | None = None,
    joint_radius: float | None = None,
) -> tuple[np.ndarray, float, float, TimerStats]:
    N, d = X.shape
    stats = TimerStats()
    t0 = time.perf_counter()

    w = cp.Variable(d)
    lam = cp.Variable(nonneg=True)
    s = cp.Variable(N)
    margin = cp.multiply(y, X @ w)

    constraints = [
        s >= cp.logistic(-margin),
        s >= cp.logistic(margin) - kappa * lam,
        cp.norm(w, 2) <= lam,
    ]
    if w_radius is not None:
        constraints.append(cp.norm(w, 2) <= float(w_radius))
    if lambda_cap is not None:
        constraints.append(lam <= float(lambda_cap))
    if joint_radius is not None:
        constraints.append(cp.norm(cp.hstack([w, lam]), 2) <= float(joint_radius))
    prob = cp.Problem(cp.Minimize(rho * lam + cp.sum(s) / N), constraints)

    ts = time.perf_counter()
    used = _try_cvxpy_solve(prob, solver_preference=solver_preference, verbose=verbose)
    stats.solve_time = time.perf_counter() - ts
    stats.solve_calls = 1
    stats.solver = used

    w_val = np.asarray(w.value, dtype=np.float64).reshape(-1)
    lam_val = float(lam.value)
    obj = logistic_dro_objective(X, y, w_val, lam_val, kappa, rho)
    stats.total_time = time.perf_counter() - t0
    return w_val, lam_val, obj, stats


def solve_weighted_cvxpy(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    kappa: float,
    rho: float,
    solver_preference: str = "MOSEK",
    verbose: bool = False,
    w_radius: float | None = None,
    lambda_cap: float | None = None,
    joint_radius: float | None = None,
) -> tuple[np.ndarray, float, float, TimerStats]:
    M, d = X.shape
    stats = TimerStats()
    t0 = time.perf_counter()

    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / max(float(np.sum(weights)), 1e-12)

    w = cp.Variable(d)
    lam = cp.Variable(nonneg=True)
    s = cp.Variable(M)
    margin = cp.multiply(y, X @ w)

    constraints = [
        s >= cp.logistic(-margin),
        s >= cp.logistic(margin) - kappa * lam,
        cp.norm(w, 2) <= lam,
    ]
    if w_radius is not None:
        constraints.append(cp.norm(w, 2) <= float(w_radius))
    if lambda_cap is not None:
        constraints.append(lam <= float(lambda_cap))
    if joint_radius is not None:
        constraints.append(cp.norm(cp.hstack([w, lam]), 2) <= float(joint_radius))
    prob = cp.Problem(cp.Minimize(rho * lam + weights @ s), constraints)

    ts = time.perf_counter()
    used = _try_cvxpy_solve(prob, solver_preference=solver_preference, verbose=verbose)
    stats.solve_time = time.perf_counter() - ts
    stats.solve_calls = 1
    stats.solver = used

    w_val = np.asarray(w.value, dtype=np.float64).reshape(-1)
    lam_val = float(lam.value)
    obj = logistic_weighted_dro_objective(X, y, weights, w_val, lam_val, kappa, rho)
    stats.total_time = time.perf_counter() - t0
    return w_val, lam_val, obj, stats


def make_uniform_coreset(n: int, coreset_ratio: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray, TimerStats]:
    stats = TimerStats()
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    s = int(np.ceil(float(coreset_ratio) * n))
    s = max(1, min(n, s))
    idx = rng.choice(n, size=s, replace=False)
    weights = np.full(s, n / s, dtype=np.float64)
    stats.construct_time = time.perf_counter() - t0
    stats.total_time = stats.construct_time
    return idx.astype(int), weights, stats


def paper_logit_query_h(X: np.ndarray, y: np.ndarray, beta: np.ndarray, b: float, lamb: float, gamma: float) -> np.ndarray:
    m = y * (X @ np.asarray(beta).reshape(-1) - float(b))
    clean = np.logaddexp(0.0, -m)
    robust = np.logaddexp(0.0, m) - float(gamma) * float(lamb)
    return np.maximum(clean, robust).reshape(-1)


def paper_cal_sample_base(coreset_size: int, N: int, k: float = 1.0) -> int:
    all_size = 0.0
    for i in range(N + 1):
        all_size += np.power(1.0 + 1.0 / (np.power(2.0, i) * k), 2.0)
    return int(np.floor(float(coreset_size) / max(all_size, 1e-12)))


def paper_layer_coreset_indices_weights_from_scores(
    scores: np.ndarray,
    coreset_size: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = f.size
    coreset_size = int(max(1, min(n, coreset_size)))
    f[~np.isfinite(f)] = 0.0
    f = np.maximum(f, 0.0)

    L_max = float(np.max(f)) if f.size else 0.0
    H = float(np.sum(f) / max(n, 1))
    if L_max <= 1e-14 or H <= 1e-14:
        idx = rng.choice(n, size=coreset_size, replace=False)
        weights = np.full(coreset_size, n / coreset_size, dtype=np.float64)
        return idx.astype(int), weights

    N_layers = int(np.ceil(np.log2(max(L_max / H, 1.0))))
    kk = 1.0
    sample_base = paper_cal_sample_base(coreset_size=coreset_size, N=N_layers, k=kk)

    sampled_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []

    for i in range(1, N_layers + 1):
        index_i = np.where((f > H * pow(2.0, i - 1)) & (f <= H * pow(2.0, i)))[0]
        sample_num_i = int(sample_base * np.power(1.0 + 1.0 / (np.power(2.0, i) * kk), 2.0))
        if sample_num_i <= 0 or index_i.size == 0:
            continue
        if sample_num_i <= index_i.size:
            choice = rng.choice(index_i, size=sample_num_i, replace=False)
            sampled_parts.append(choice.astype(int))
            weight_parts.append(np.ones(sample_num_i, dtype=np.float64) * (index_i.size / sample_num_i))
        else:
            sampled_parts.append(index_i.astype(int))
            weight_parts.append(np.ones(index_i.size, dtype=np.float64))

    used = int(sum(part.size for part in sampled_parts))
    index_0 = np.where(f <= H)[0]
    sample_num_0 = int(max(0, coreset_size - used))
    if sample_num_0 > 0 and index_0.size > 0:
        if sample_num_0 <= index_0.size:
            choice = rng.choice(index_0, size=sample_num_0, replace=False)
            sampled_parts.append(choice.astype(int))
            weight_parts.append(np.ones(sample_num_0, dtype=np.float64) * (index_0.size / sample_num_0))
        else:
            sampled_parts.append(index_0.astype(int))
            weight_parts.append(np.ones(index_0.size, dtype=np.float64))

    if not sampled_parts:
        idx = rng.choice(n, size=coreset_size, replace=False)
        weights = np.full(coreset_size, n / coreset_size, dtype=np.float64)
        return idx.astype(int), weights

    idx = np.concatenate(sampled_parts).astype(int)
    weights = np.concatenate(weight_parts).astype(np.float64)
    if idx.size > coreset_size:
        keep = np.argsort(weights)[::-1][:coreset_size]
        idx = idx[keep]
        weights = weights[keep]
    return idx, weights


def make_paper_dualcore_logistic_coreset(
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    coreset_ratio: float,
    solver_preference: str = "MOSEK",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, TimerStats, dict]:
    stats = TimerStats()
    t0 = time.perf_counter()
    N = X.shape[0]
    coreset_size = max(1, min(N, int(np.ceil(float(coreset_ratio) * N))))

    C0, W0, _ = make_uniform_coreset(N, coreset_ratio, seed=seed)
    ta = time.perf_counter()
    w_anchor, lam_anchor, obj_anchor, st_anchor = solve_weighted_cvxpy(
        X[C0], y[C0], W0, kappa=kappa, rho=rho, solver_preference=solver_preference
    )
    stats.anchor_time = time.perf_counter() - ta

    tl = time.perf_counter()
    scores = paper_logit_query_h(X, y, w_anchor, b=0.0, lamb=lam_anchor, gamma=kappa)
    idx, weights = paper_layer_coreset_indices_weights_from_scores(scores, coreset_size, seed=seed + 1729)
    stats.layer_time = time.perf_counter() - tl

    stats.construct_time = time.perf_counter() - t0
    stats.total_time = stats.construct_time
    stats.solve_time = st_anchor.solve_time
    stats.solve_calls = st_anchor.solve_calls
    info = {
        "anchor_obj": obj_anchor,
        "anchor_lam": lam_anchor,
        "anchor_norm": float(np.linalg.norm(w_anchor)),
        "anchor_time": stats.anchor_time,
        "layer_time": stats.layer_time,
    }
    return idx, weights, stats, info


def soc_project(w: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    r = float(np.linalg.norm(w))
    t = float(lam)
    if r <= t:
        return w, t
    if r <= -t:
        return np.zeros_like(w), 0.0
    alpha = (r + t) / (2.0 * r)
    w_proj = alpha * w
    lam_proj = 0.5 * (r + t)
    if lam_proj < 0.0:
        return np.zeros_like(w), 0.0
    return w_proj, lam_proj


def logistic_minibatch_grad(
    Xb: np.ndarray,
    yb: np.ndarray,
    w: np.ndarray,
    lam: float,
    kappa: float,
    rho: float,
) -> tuple[np.ndarray, float]:
    B = max(1, Xb.shape[0])
    m = yb * (Xb @ w)
    clean = np.logaddexp(0.0, -m)
    robust = np.logaddexp(0.0, m) - kappa * float(lam)
    use_robust = robust > clean

    coeff_m = np.empty_like(m)

    coeff_m[~use_robust] = -sigmoid_np(-m[~use_robust])

    coeff_m[use_robust] = sigmoid_np(m[use_robust])


    gw = Xb.T @ (coeff_m * yb) / B
    glam = float(rho - kappa * np.mean(use_robust))
    return gw, glam


def logistic_per_sample_loss_subgradients(
    Xb: np.ndarray,
    yb: np.ndarray,
    w: np.ndarray,
    lam: float,
    kappa: float,
) -> np.ndarray:
    m = yb * (Xb @ w)
    clean = np.logaddexp(0.0, -m)
    robust = np.logaddexp(0.0, m) - kappa * float(lam)
    use_robust = robust > clean
    coeff_m = np.empty_like(m)
    coeff_m[~use_robust] = -sigmoid_np(-m[~use_robust])
    coeff_m[use_robust] = sigmoid_np(m[use_robust])
    gw = Xb * (coeff_m * yb)[:, None]
    glam = np.where(use_robust, -float(kappa), 0.0)
    return np.column_stack([gw, glam])


def domain_project(
    w: np.ndarray,
    lam: float,
    w_radius: float | None = None,
    lambda_cap: float | None = None,
    joint_radius: float | None = None,
) -> tuple[np.ndarray, float]:
    w, lam = soc_project(np.asarray(w, dtype=np.float64), float(lam))
    r = float(np.linalg.norm(w))
    B = float(w_radius) if w_radius is not None else float("inf")
    L = float(lambda_cap) if lambda_cap is not None else float("inf")
    if B <= 0.0 or L < 0.0:
        raise ValueError("classification domain caps must be positive")
    if np.isfinite(B) or np.isfinite(L):
        upper_s = min(B, L)
        candidates: list[tuple[float, float]] = []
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
    if joint_radius is not None:
        radius = float(joint_radius)
        if radius <= 0.0:
            raise ValueError("joint_radius must be positive.")
        norm = float(np.sqrt(np.dot(w, w) + lam * lam))
        if norm > radius:
            scale = radius / norm
            w = w * scale
            lam = lam * scale
    return w, lam


def logistic_project_theta(
    theta: np.ndarray,
    d: int,
    w_radius: float | None = None,
    lambda_cap: float | None = None,
    joint_radius: float | None = None,
) -> np.ndarray:
    w, lam = domain_project(theta[:d], float(theta[d]), w_radius, lambda_cap, joint_radius)
    return np.concatenate([w, np.array([lam], dtype=np.float64)])


def projected_minibatch_step(
    w: np.ndarray,
    lam: float,
    Xb: np.ndarray,
    yb: np.ndarray,
    kappa: float,
    rho: float,
    eta: float,
    w_radius: float | None = None,
    lambda_cap: float | None = None,
    joint_radius: float | None = None,
) -> tuple[np.ndarray, float]:
    gw, glam = logistic_minibatch_grad(Xb, yb, w, lam, kappa, rho)
    w_new = w - eta * gw
    lam_new = lam - eta * glam
    return domain_project(w_new, lam_new, w_radius, lambda_cap, joint_radius)


def _golden_section_minimize_1d(f, lo: float, hi: float, tol: float = 1e-5, max_iter: int = 80) -> tuple[float, float]:
    lo = float(lo)
    hi = float(hi)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi < lo:
        raise ValueError(f"Invalid interval [{lo}, {hi}]")
    if hi - lo <= tol * max(1.0, abs(hi)):
        x = 0.5 * (lo + hi)
        return x, float(f(x))

    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc = float(f(c))
    fd = float(f(d))
    for _ in range(int(max_iter)):
        if abs(hi - lo) <= tol * max(1.0, abs(hi)):
            break
        if fc <= fd:
            hi = d
            d = c
            fd = fc
            c = hi - gr * (hi - lo)
            fc = float(f(c))
        else:
            lo = c
            c = d
            fc = fd
            d = lo + gr * (hi - lo)
            fd = float(f(d))
    x = 0.5 * (lo + hi)
    return x, float(f(x))


def ray_polish_logistic(
    w: np.ndarray,
    lam: float,
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    alpha_max: float = 100.0,
    expand_rounds: int = 3,
    tol: float = 1e-4,
    max_outer_iter: int = 60,
    max_inner_iter: int = 50,
) -> tuple[np.ndarray, float, float, float]:
    w = np.asarray(w, dtype=np.float64)
    nrm = float(np.linalg.norm(w))
    if nrm <= 1e-12 or X.shape[0] == 0:
        obj = logistic_dro_objective(X, y, w, lam, kappa, rho)
        return w, float(lam), 1.0, obj

    v = w / nrm
    z = y * (X @ v)
    max_pos_z = max(0.0, float(np.max(z))) if z.size else 0.0

    cache: dict[float, tuple[float, float]] = {}

    def best_lambda_for_alpha(alpha: float) -> tuple[float, float]:
        alpha = max(0.0, float(alpha))
        clean = np.logaddexp(0.0, -alpha * z)
        robust_base = np.logaddexp(0.0, alpha * z)
        lam_lo = alpha
        if kappa <= 0.0 or max_pos_z <= 0.0:
            lam_star = lam_lo
            val = float(rho * lam_star + np.mean(np.maximum(clean, robust_base - kappa * lam_star)))
            return lam_star, val
        lam_hi = max(lam_lo, alpha * max_pos_z / float(kappa))
        if lam_hi <= lam_lo + 1e-12:
            lam_star = lam_lo
            val = float(rho * lam_star + np.mean(np.maximum(clean, robust_base - kappa * lam_star)))
            return lam_star, val

        def phi_lam(lam_scalar: float) -> float:
            return float(rho * lam_scalar + np.mean(np.maximum(clean, robust_base - kappa * lam_scalar)))

        lam_star, val = _golden_section_minimize_1d(
            phi_lam, lam_lo, lam_hi, tol=tol, max_iter=max_inner_iter
        )
        return float(lam_star), float(val)

    def phi_alpha(alpha: float) -> float:

        key = round(float(alpha), 12)
        if key not in cache:
            cache[key] = best_lambda_for_alpha(float(alpha))
        return cache[key][1]


    hi = max(float(alpha_max), 2.0 * nrm, 1.0)
    for _ in range(int(expand_rounds)):
        f_hi = phi_alpha(hi)
        f_mid = phi_alpha(0.5 * hi)
        if f_hi < f_mid:
            hi *= 2.0
        else:
            break

    alpha_star, val_star = _golden_section_minimize_1d(
        phi_alpha, 0.0, hi, tol=tol, max_iter=max_outer_iter
    )
    lam_star, val_star = best_lambda_for_alpha(alpha_star)
    w_star = float(alpha_star) * v
    return w_star, float(lam_star), float(alpha_star), float(val_star)

def projected_weighted_optimizer(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    kappa: float,
    rho: float,
    steps: int = 3000,
    batch_size: int = 512,
    eta0: float = 0.25,
    seed: int = 0,
    w0: Optional[np.ndarray] = None,
    lam0: Optional[float] = None,
) -> tuple[np.ndarray, float, float, TimerStats]:
    rng = np.random.default_rng(seed)
    stats = TimerStats()
    t0 = time.perf_counter()
    M, d = X.shape
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    p = weights / max(float(np.sum(weights)), 1e-12)
    w = np.zeros(d, dtype=np.float64) if w0 is None else np.asarray(w0, dtype=np.float64).copy()
    lam = max(float(np.linalg.norm(w)), 1.0) if lam0 is None else float(lam0)
    w, lam = soc_project(w, lam)

    for t in range(int(steps)):
        size = min(int(batch_size), M)
        idx = rng.choice(M, size=size, replace=True, p=p)
        eta = float(eta0) / math.sqrt(t + 1.0)
        w, lam = projected_minibatch_step(w, lam, X[idx], y[idx], kappa, rho, eta)

    obj = logistic_weighted_dro_objective(X, y, weights, w, lam, kappa, rho)
    stats.steps = int(steps)
    stats.solve_time = time.perf_counter() - t0
    stats.total_time = stats.solve_time
    return w, float(lam), obj, stats


def p2l_cvxpy_logistic(
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    tau: float = 1e-3,
    add_batch: int = 512,
    max_add: Optional[int] = None,
    max_active_ratio: Optional[float] = None,
    score_mode: str = "branch_grad",
    stop_quantile: float = 0.995,
    solver_preference: str = "MOSEK",
    seed: int = 0,
) -> tuple[np.ndarray, float, np.ndarray, float, TimerStats]:
    rng = np.random.default_rng(seed)
    N, d = X.shape
    if max_add is None:
        max_add = N
    if max_active_ratio is not None:
        max_add = min(int(max_add), max(1, int(math.ceil(float(max_active_ratio) * N))))
    stats = TimerStats()
    t0 = time.perf_counter()


    init_size = min(add_batch, N, max_add)
    T = list(rng.choice(N, size=init_size, replace=False).astype(int))
    in_T = np.zeros(N, dtype=bool)
    in_T[T] = True

    w = np.zeros(d, dtype=np.float64)
    lam = 1.0
    batch_sizes = []

    while True:
        T_idx = np.asarray(T, dtype=int)
        w, lam, _objT, st = solve_full_cvxpy(X[T_idx], y[T_idx], kappa, rho, solver_preference=solver_preference)
        stats.solve_time += st.solve_time
        stats.solve_calls += 1
        stats.outer_iters += 1

        ts = time.perf_counter()
        scores = logistic_active_score_all(X, y, w, lam, kappa, mode=score_mode)
        stats.score_time += time.perf_counter() - ts

        remaining = np.where(~in_T)[0]
        if remaining.size == 0 or len(T) >= max_add:
            break
        rem_scores = scores[remaining]
        q = float(np.quantile(rem_scores, stop_quantile)) if rem_scores.size else 0.0
        if q <= tau:
            break

        b = min(add_batch, remaining.size, max_add - len(T))
        if b <= 0:
            break
        top_local = np.argpartition(-rem_scores, kth=b - 1)[:b]
        new = remaining[top_local]
        T.extend(new.astype(int).tolist())
        in_T[new] = True
        batch_sizes.append(int(b))

    obj = logistic_dro_objective(X, y, w, lam, kappa, rho)
    stats.total_time = time.perf_counter() - t0
    stats.avg_batch = float(np.mean(batch_sizes)) if batch_sizes else 0.0
    return w, float(lam), np.asarray(T, dtype=int), obj, stats


def perturbation_ratio_for_batch(scores_T: np.ndarray, scores_new: np.ndarray) -> float:
    if scores_T.size == 0 or scores_new.size == 0:
        return float("inf")
    mean_T = float(np.mean(scores_T))
    mean_new = float(np.mean(scores_new))
    return float(max(0.0, mean_new - mean_T) / max(mean_T, 1e-12))


def _top_scores_class_balanced(
    scores: np.ndarray,
    y: np.ndarray,
    k: int,
    eligible: Optional[np.ndarray] = None,
) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if eligible is None:
        eligible = np.arange(scores.size, dtype=int)
    else:
        eligible = np.asarray(eligible, dtype=int)
    k = int(max(0, min(k, eligible.size)))
    if k <= 0:
        return np.array([], dtype=int)

    selected: list[int] = []
    per_class = {1.0: k // 2 + (k % 2), -1.0: k // 2}
    for cls in (1.0, -1.0):
        cls_idx = eligible[y[eligible] == cls]
        q = min(int(per_class[cls]), int(cls_idx.size))
        if q > 0:
            local = np.argpartition(-scores[cls_idx], kth=q - 1)[:q]
            picked = cls_idx[local]
            picked = picked[np.argsort(scores[picked])[::-1]]
            selected.extend(picked.astype(int).tolist())


    if len(selected) < k:
        already = np.zeros(scores.size, dtype=bool)
        if selected:
            already[np.asarray(selected, dtype=int)] = True
        rest = eligible[~already[eligible]]
        need = min(k - len(selected), rest.size)
        if need > 0:
            local = np.argpartition(-scores[rest], kth=need - 1)[:need]
            picked = rest[local]
            picked = picked[np.argsort(scores[picked])[::-1]]
            selected.extend(picked.astype(int).tolist())

    return np.asarray(selected[:k], dtype=int)


def _rank_by_score_prefix(scores: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    eligible = np.asarray(eligible, dtype=int)
    if eligible.size == 0:
        return eligible
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)

    order = np.lexsort((eligible, -scores[eligible]))
    return eligible[order].astype(int)


def _prefix_perturbation_delta(
    losses_T: np.ndarray,
    prefix_losses_cumsum: np.ndarray,
    b: int,
    m: int,
) -> float:
    if b <= 0:
        return 0.0
    mean_T = float(np.mean(losses_T)) if losses_T.size else 0.0
    mean_B = float(prefix_losses_cumsum[b - 1] / float(b))
    return float((b / float(m + b)) * max(0.0, mean_B - mean_T))


def p2l_projected_trust_region_logistic(
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    tau: float = 1e-3,
    stop_quantile: float = 0.995,
    max_add: Optional[int] = None,
    max_active_ratio: Optional[float] = None,
    score_mode: str = "branch_grad",
    K_inner: int = 30,
    eta0: float = 0.25,
    inner_batch_size: int = 512,
    candidate_batch_sizes: tuple[int, ...] = (64, 128, 256, 512, 1024),
    batch_cap_init: int = 512,
    max_batch_absolute: int = 1024,
    trust_eta_low: float = 0.25,
    trust_eta_high: float = 0.75,
    trust_shrink: float = 0.5,
    trust_grow: float = 1.5,
    bootstrap_outer_iters: int = 1,
    bootstrap_batch: int = 512,
    final_polish_steps: int = 1000,
    final_polish_batch: int = 1024,
    final_polish_eta0: float = 0.05,
    ray_polish: bool = True,
    ray_polish_alpha_max: float = 100.0,
    ray_polish_tol: float = 1e-4,
    ray_polish_outer_iter: int = 60,
    ray_polish_inner_iter: int = 50,
    warm_start_mode: str = "standard_logistic",
    warm_start_steps: int = 250,
    warm_start_lr: float = 0.25,
    bootstrap_strategy: str = "top_prefix",
    perturbation_target: Optional[float] = None,
    pafo_alpha: float = 0.10,
    pafo_tau_floor: float = 1.0e-12,
    max_batch_fraction_of_T: float = 0.25,
    selected_trust_eps: float = 1.0e-12,
    stop_rule: str = "max",
    pafo_batching: str = "objective_perturbation",
    shock_fraction: float = 0.25,
    adaptive_c_sigma: float = 0.5,
    adaptive_s_min: float = 0.05,
    adaptive_s_max: float = 0.5,
    eta_grow: float = 1.0,
    J_max: Optional[int] = None,
    residual_check_every: int = 5,
    residual_budget_target_fraction: float = 0.35,
    residual_budget_min_shock_fraction: float = 0.03,
    residual_budget_allow_uncertified_growth: bool = False,
    residual_budget_min_batch_if_certified: int = 1,
    residual_budget_max_batch_absolute: int | None = None,
    residual_budget_max_batch_fraction_remaining: float | None = None,
    residual_budget_shock_clip_eps: float = 1e-12,
    oracle_safe_initial_selected_size: int = 512,
    oracle_safe_initial_selection_strategy: str = "fixed_prefix",
    oracle_safe_residual_policy: str = "direct_gamma",
    oracle_safe_correction_residual_fraction: float = 0.01,
    oracle_safe_target_growth_batch: int = 128,
    oracle_safe_residual_schedule: str = "constant",
    oracle_safe_invariant_tolerance: float = 1e-9,
    correction_optimizer: str = "projected_subgradient",
    proximal_bundle_config: dict | None = None,
    w_radius: float | None = None,
    lambda_cap: float | None = None,
    joint_radius: float | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, float, np.ndarray, float, TimerStats]:
    rng = np.random.default_rng(seed)
    N, d = X.shape
    if max_add is None:
        max_add = N
    if max_active_ratio is not None:
        max_add = min(int(max_add), max(1, int(math.ceil(float(max_active_ratio) * N))))
    stats = TimerStats()
    t0 = time.perf_counter()


    if str(warm_start_mode).lower() in ("standard_logistic", "logistic", "full_logistic"):
        ts = time.perf_counter()
        w = _fit_standard_logistic_direction(X, y, steps=int(warm_start_steps), lr=float(warm_start_lr), l2=1e-3)
        stats.active_time += time.perf_counter() - ts
        lam = max(float(np.linalg.norm(w)), 1.0)
        w, lam = domain_project(w, lam, w_radius, lambda_cap, joint_radius)
    else:
        w = np.zeros(d, dtype=np.float64)
        lam = 1.0

    T: list[int] = []
    in_T = np.zeros(N, dtype=bool)
    batch_cap = int(max(1, batch_cap_init))
    ratios: list[float] = []
    batch_sizes: list[int] = []
    step_counter = 0
    batching_mode = str(pafo_batching or "").lower()
    use_oracle_safe_prefix = batching_mode == "oracle_residual_budget_safe_prefix"
    use_residual_budget = batching_mode in ("residual_budget", "residual_budget_splitting")
    use_adaptive_shock = batching_mode in ("adaptive_stationarity_shock", "adaptive_gradient_shock", "adaptive_shock")
    use_gradient_shock = use_oracle_safe_prefix or use_residual_budget or use_adaptive_shock or batching_mode in ("gradient_shock", "stationarity_shock", "gradient_perturbation")
    correction_optimizer_name = str(correction_optimizer or "projected_subgradient").lower()
    if correction_optimizer_name not in ("projected_subgradient", "proximal_bundle"):
        raise ValueError(f"Unknown correction_optimizer: {correction_optimizer}")
    use_proximal_bundle = correction_optimizer_name == "proximal_bundle"
    if use_proximal_bundle and not use_oracle_safe_prefix:
        raise ValueError("proximal_bundle correction requires oracle_residual_budget_safe_prefix batching.")
    bundle_config = ProximalBundleConfig.from_dict(proximal_bundle_config)
    bundle_state = None
    bundle_serious_steps = 0
    bundle_null_steps = 0
    bundle_iterations = 0
    bundle_master_iterations = 0
    bundle_exact_evals = 0
    bundle_transport_cuts = 0
    bundle_transport_evals = 0
    bundle_master_failures = 0
    bundle_oracle_gate_stalls = 0
    bundle_last_gap = float("nan")
    bundle_last_model_error = float("nan")
    bundle_last_displacement = float("nan")
    bundle_selected_eval_time = 0.0
    bundle_master_time = 0.0
    bundle_transport_time = 0.0
    bundle_projection_time = 0.0
    if use_oracle_safe_prefix:
        if str(stop_rule).lower() not in ("max", "p2l", "stop"):
            raise ValueError("oracle_residual_budget_safe_prefix requires stop_rule='max'.")
        if int(final_polish_steps) != 0 or bool(ray_polish):
            raise ValueError("oracle_residual_budget_safe_prefix requires all final polishing to be disabled.")
        if float(residual_budget_target_fraction) < 0.0:
            raise ValueError("residual_budget.target_residual_fraction must be nonnegative.")
        if J_max is not None and int(J_max) < 0:
            raise ValueError("J_max must be nonnegative.")
        if int(residual_check_every) < 1:
            raise ValueError("residual_check_every must be at least one.")
    shock_values: list[float] = []
    shock_fractions: list[float] = []
    residual_values: list[float] = []
    gate_failures = 0
    inner_steps_used: list[int] = []
    adaptive_trace: list[dict[str, float | int | bool | str]] = []
    termination_reason = "not_finished"
    p2l_stop_satisfied = False
    certified_run = False


    b0 = min(int(bootstrap_batch), N, max_add)
    if use_oracle_safe_prefix:
        if str(oracle_safe_initial_selection_strategy).lower() != "fixed_prefix":
            raise ValueError("oracle_residual_budget_safe_prefix currently requires fixed_prefix initialization.")
        b0 = min(max(1, int(oracle_safe_initial_selected_size)), N, max_add)
        init = np.arange(b0, dtype=int)
        T.extend(init.astype(int).tolist())
        in_T[init] = True
        batch_sizes.append(int(b0))
    elif b0 > 0:
        ts = time.perf_counter()
        init_scores = logistic_active_score_all(X, y, w, lam, kappa, mode=score_mode)
        stats.score_time += time.perf_counter() - ts
        ordered0 = _rank_by_score_prefix(init_scores, np.arange(N, dtype=int))
        init = ordered0[:b0]
        T.extend(init.astype(int).tolist())
        in_T[init] = True
        batch_sizes.append(int(b0))

    R_x = float(np.max(np.linalg.norm(X, axis=1))) if X.size else 1.0
    G_l = math.sqrt(R_x * R_x + float(kappa) ** 2)

    def oracle_quantities(T_idx: np.ndarray):
        loss_grads = logistic_per_sample_loss_subgradients(X[T_idx], y[T_idx], w, lam, kappa)
        g_T_loss = np.mean(loss_grads, axis=0)
        g_r = np.zeros(d + 1, dtype=np.float64)
        g_r[-1] = float(rho)
        s_T = g_r + g_T_loss
        theta = np.concatenate([w, np.array([lam], dtype=np.float64)])
        p = soc_oracle_residual(theta, s_T)
        H = selected_history_shock_bound(G_l, g_T_loss)
        return loss_grads, g_T_loss, p, H

    def bundle_mean_loss_components(theta_eval: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
        theta_eval = logistic_project_theta(theta_eval, d, w_radius, lambda_cap, joint_radius)
        w_eval = theta_eval[:d]
        lam_eval = float(theta_eval[d])
        losses = logistic_dro_slack_all(X[idx], y[idx], w_eval, lam_eval, kappa)
        loss_grads = logistic_per_sample_loss_subgradients(X[idx], y[idx], w_eval, lam_eval, kappa)
        return float(np.mean(losses)), np.mean(loss_grads, axis=0)

    def bundle_selected_objective(theta_eval: np.ndarray, idx: np.ndarray) -> SelectedObjectiveEvaluation:
        theta_eval = logistic_project_theta(theta_eval, d, w_radius, lambda_cap, joint_radius)
        mean_loss, mean_loss_grad = bundle_mean_loss_components(theta_eval, idx)
        reg_grad = np.zeros(d + 1, dtype=np.float64)
        reg_grad[-1] = float(rho)
        reg_value = float(rho * float(theta_eval[d]))
        return SelectedObjectiveEvaluation(
            theta=theta_eval,
            objective_value=float(reg_value + mean_loss),
            full_subgradient=reg_grad + mean_loss_grad,
            regularizer_value=reg_value,
            regularizer_subgradient=reg_grad,
            mean_selected_loss=mean_loss,
            mean_selected_loss_subgradient=mean_loss_grad,
        )

    def bundle_oracle_residual(theta_eval: np.ndarray, idx: np.ndarray) -> float:
        theta_eval = logistic_project_theta(theta_eval, d, w_radius, lambda_cap, joint_radius)
        loss_grads = logistic_per_sample_loss_subgradients(X[idx], y[idx], theta_eval[:d], float(theta_eval[d]), kappa)
        g_T_loss = np.mean(loss_grads, axis=0)
        g_r = np.zeros(d + 1, dtype=np.float64)
        g_r[-1] = float(rho)
        return float(soc_oracle_residual(theta_eval, g_r + g_T_loss))

    bundle_task = CallbackBundleTask(
        dimension=d + 1,
        evaluate_selected_objective_fn=bundle_selected_objective,
        evaluate_mean_loss_components_fn=bundle_mean_loss_components,
        project_fn=lambda z: logistic_project_theta(z, d, w_radius, lambda_cap, joint_radius),
        oracle_residual_fn=bundle_oracle_residual,
    )

    def correction_target(active_size: int) -> float:
        base = float(oracle_safe_correction_residual_fraction) * G_l
        if str(oracle_safe_residual_schedule).lower() == "inverse_sqrt_active":
            return float(base / math.sqrt(max(1, int(active_size))))
        return float(base)

    def residual_band_after_correction(epsilon: float, H: float, active_size: int, violator_count: int) -> tuple[float, int]:
        if str(oracle_safe_residual_policy).lower() == "direct_gamma":
            return float(residual_budget_target_fraction) * G_l, int(max(0, violator_count))
        target = max(1, int(oracle_safe_target_growth_batch))
        target = min(target, int(max_add - active_size), int(violator_count))
        if residual_budget_max_batch_absolute is not None:
            target = min(target, int(residual_budget_max_batch_absolute))
        target = max(0, int(target))
        if target <= 0:
            return float(epsilon), 0
        return float(epsilon + float(H) * target / float(active_size + target)), target

    while True:
        if len(T) <= 0:
            termination_reason = "empty_active_set"
            break
        if len(T) >= max_add:
            termination_reason = "max_add_reached_with_violators" if use_oracle_safe_prefix else "max_add_reached"
            break

        stats.outer_iters += 1
        T_idx = np.asarray(T, dtype=int)
        remaining = np.where(~in_T)[0]
        if remaining.size == 0:
            break

        current_shock_fraction = float(shock_fraction)
        if use_gradient_shock:
            if use_oracle_safe_prefix:
                loss_grads_T, g_T_loss, residual, H_k = oracle_quantities(T_idx)
                correction_epsilon = correction_target(T_idx.size)
                target_residual_band = float("nan")
                sigma_k = float("nan")
                one_point_required = float("nan")
                residual_pre = float(residual)
                gate_threshold = correction_epsilon
                current_shock_fraction = float("nan")
            else:
                gw_full, glam_full = logistic_minibatch_grad(X[T_idx], y[T_idx], w, lam, kappa, rho)
                theta = np.concatenate([w, np.array([lam], dtype=np.float64)])
                grad = np.concatenate([gw_full, np.array([glam_full], dtype=np.float64)])
                eta_check = float(eta0) / math.sqrt(step_counter + 1.0)
                residual = projected_gradient_residual(theta, grad, eta_check, lambda z: logistic_project_theta(z, d, w_radius, lambda_cap, joint_radius))
                residual_pre = float(residual)
                if use_adaptive_shock:
                    current_shock_fraction = adaptive_shock_fraction(residual, G_l, adaptive_c_sigma, adaptive_s_min, adaptive_s_max)
                target_residual_band = float(residual_budget_target_fraction) * G_l if use_residual_budget else float("nan")
                min_shock_budget = float(residual_budget_min_shock_fraction) * G_l if use_residual_budget else 0.0
                sigma_k = float(current_shock_fraction) * G_l
                gate_threshold = max(0.0, target_residual_band - min_shock_budget) if use_residual_budget else float(eta_grow) * sigma_k
            max_steps = int(bundle_config.max_bundle_iterations) if (use_proximal_bundle and use_oracle_safe_prefix) else int(K_inner if J_max is None else J_max)
            steps_done = 0
            if use_proximal_bundle and use_oracle_safe_prefix:
                theta0 = np.concatenate([w, np.array([lam], dtype=np.float64)])
                correction = solve_selected_with_proximal_bundle(
                    bundle_task,
                    T_idx,
                    theta0,
                    bundle_state,
                    correction_epsilon,
                    bundle_config,
                    outer_iter=stats.outer_iters,
                )
                bundle_state = correction.bundle_state
                theta_new = logistic_project_theta(correction.theta, d, w_radius, lambda_cap, joint_radius)
                w = theta_new[:d].copy()
                lam = float(theta_new[d])
                steps_done = int(correction.bundle_iterations)
                stats.solve_time += float(sum(correction.timing.values()))
                bundle_selected_eval_time += float(correction.timing.get("selected_eval_time", 0.0))
                bundle_master_time += float(correction.timing.get("master_time", 0.0))
                bundle_transport_time += float(correction.timing.get("transport_time", 0.0))
                bundle_projection_time += float(correction.timing.get("projection_time", 0.0))
                stats.solve_calls += 1
                bundle_serious_steps += int(correction.serious_steps)
                bundle_null_steps += int(correction.null_steps)
                bundle_iterations += int(correction.bundle_iterations)
                bundle_master_iterations += int(correction.total_master_iterations)
                bundle_exact_evals += int(correction.exact_selected_oracle_evaluations)
                bundle_transport_cuts += int(correction.trace_rows[-1].get("transported_cut_count", 0)) if correction.trace_rows else 0
                bundle_transport_evals += int(correction.trace_rows[-1].get("transport_batch_evaluations", 0)) if correction.trace_rows else 0
                bundle_last_gap = float(correction.last_master_gap)
                bundle_last_model_error = float(correction.last_model_error)
                bundle_last_displacement = float(correction.last_displacement_norm)
                adaptive_trace.extend(correction.trace_rows)
                if correction.status == "master_solve_failed":
                    bundle_master_failures += 1
                if correction.status == "oracle_gate_stalled":
                    bundle_oracle_gate_stalls += 1
                if correction.status != "correction_target_satisfied":
                    residual = float(correction.oracle_residual_final)
                    residual_values.append(float(residual))
                    inner_steps_used.append(int(steps_done))
                    gate_failures += 1
                    termination_reason = correction.status
                    certified_run = False
                    break
            else:
                check_every = max(1, int(residual_check_every))
                ts = time.perf_counter()
                while steps_done <= max_steps:
                    if use_oracle_safe_prefix:
                        loss_grads_T, g_T_loss, residual, H_k = oracle_quantities(T_idx)
                        correction_epsilon = correction_target(T_idx.size)
                        gate_threshold = correction_epsilon
                    else:
                        gw_full, glam_full = logistic_minibatch_grad(X[T_idx], y[T_idx], w, lam, kappa, rho)
                        theta = np.concatenate([w, np.array([lam], dtype=np.float64)])
                        grad = np.concatenate([gw_full, np.array([glam_full], dtype=np.float64)])
                        eta_check = float(eta0) / math.sqrt(step_counter + 1.0)
                        residual = projected_gradient_residual(theta, grad, eta_check, lambda z: logistic_project_theta(z, d, w_radius, lambda_cap, joint_radius))
                    if (residual <= correction_epsilon if use_oracle_safe_prefix else residual <= gate_threshold):
                        break
                    if steps_done >= max_steps:
                        break
                    size = min(int(inner_batch_size), T_idx.size)
                    pick = rng.integers(0, T_idx.size, size=size)
                    idx = T_idx[pick]
                    eta = float(eta0) / math.sqrt(step_counter + 1.0)
                    step_counter += 1
                    steps_done += 1
                    w, lam = projected_minibatch_step(w, lam, X[idx], y[idx], kappa, rho, eta, w_radius, lambda_cap, joint_radius)
                stats.solve_time += time.perf_counter() - ts
                stats.solve_calls += 1
            if use_oracle_safe_prefix:
                loss_grads_T, g_T_loss, residual, H_k = oracle_quantities(T_idx)
                correction_epsilon = correction_target(T_idx.size)
                current_shock_fraction = float("nan")
            elif use_residual_budget:
                sigma_k = max(0.0, float(target_residual_band) - float(residual))
                current_shock_fraction = float(sigma_k / max(G_l, 1e-12))
            residual_values.append(float(residual))
            inner_steps_used.append(int(steps_done))
            gate_satisfied = bool(residual <= correction_epsilon) if use_oracle_safe_prefix else bool(residual <= gate_threshold)
            if not gate_satisfied:
                gate_failures += 1
                if use_oracle_safe_prefix:
                    termination_reason = "inner_correction_failed"
                    certified_run = False
                    break


        ts = time.perf_counter()
        scores = logistic_active_score_all(X, y, w, lam, kappa, mode=score_mode)
        objective_losses = logistic_dro_slack_all(X, y, w, lam, kappa)
        stats.score_time += time.perf_counter() - ts
        rank_values = objective_losses if use_oracle_safe_prefix else scores
        rem_ordered = _rank_by_score_prefix(rank_values, remaining)


        max_remaining_score = float(objective_losses[remaining].max()) if use_oracle_safe_prefix and remaining.size else (float(scores[rem_ordered[0]]) if rem_ordered.size else 0.0)
        if str(stop_rule).lower() in ("max", "p2l", "stop"):
            if max_remaining_score <= tau and stats.outer_iters > bootstrap_outer_iters:
                termination_reason = "p2l_stop_satisfied"
                p2l_stop_satisfied = True
                certified_run = bool(use_oracle_safe_prefix)
                break
        else:

            rem_scores = scores[remaining]
            q = float(np.quantile(rem_scores, stop_quantile)) if rem_scores.size else 0.0
            if q <= tau and stats.outer_iters > bootstrap_outer_iters:
                break


        if use_gradient_shock:
            if use_oracle_safe_prefix:
                violators = remaining[objective_losses[remaining] > float(tau)]
                rem_ordered = _rank_by_score_prefix(objective_losses, violators)
                target_residual_band, target_growth_batch = residual_band_after_correction(
                    correction_epsilon,
                    H_k,
                    len(T),
                    int(rem_ordered.size),
                )
                sigma_k = float(target_residual_band) - float(residual)
                one_point_required = H_k / float(len(T) + 1)
                cap_theory = certified_safe_prefix_cap(
                    len(T),
                    int(rem_ordered.size),
                    sigma_k,
                    H_k,
                    eps=float(residual_budget_shock_clip_eps),
                )
                local_cap = min(int(cap_theory), int(max_add - len(T)))
                if residual_budget_max_batch_absolute is not None:
                    local_cap = min(local_cap, int(residual_budget_max_batch_absolute))
            elif use_residual_budget:
                if not gate_satisfied and not bool(residual_budget_allow_uncertified_growth):
                    cap_theory = 0
                    local_cap = 0
                else:
                    cap_theory = residual_budget_batch_cap(
                        len(T),
                        G_l,
                        sigma_k,
                        int(remaining.size),
                        residual_budget_shock_clip_eps,
                    )
                    cap_absolute = residual_budget_max_batch_absolute if residual_budget_max_batch_absolute is not None else max_batch_absolute
                    cap_fraction = residual_budget_max_batch_fraction_remaining if residual_budget_max_batch_fraction_remaining is not None else max_batch_fraction_of_T
                    local_cap = apply_engineering_batch_caps(
                        cap_theory,
                        len(T),
                        int(remaining.size),
                        int(max_add - len(T)),
                        cap_absolute,
                        cap_fraction,
                    )
                    if local_cap <= 0 and bool(residual_budget_allow_uncertified_growth) and remaining.size > 0:
                        local_cap = min(int(residual_budget_min_batch_if_certified), int(remaining.size), int(max_add - len(T)))
            else:
                cap_theory = shock_batch_cap(
                    len(T),
                    int(remaining.size),
                    current_shock_fraction,
                    None if use_adaptive_shock else int(max_batch_absolute),
                    None if use_adaptive_shock else float(max_batch_fraction_of_T),
                )
                local_cap = min(cap_theory, int(max_add - len(T)))
        else:
            if len(T) > 0:
                frac_cap = max(1, int(math.ceil(float(max_batch_fraction_of_T) * len(T))))
            else:
                frac_cap = int(max_batch_absolute)
            local_cap = min(
                int(max(1, batch_cap)),
                int(max_batch_absolute),
                int(frac_cap),
                int(max_add - len(T)),
                int(remaining.size),
            )
        if local_cap <= 0:
            if use_oracle_safe_prefix:
                termination_reason = "invalid_configuration"
                certified_run = False
            break


        prefix = rem_ordered[:local_cap]
        losses_T = objective_losses[T_idx]
        prefix_losses = objective_losses[prefix]
        prefix_cumsum = np.cumsum(prefix_losses)

        if use_gradient_shock:
            chosen_b = local_cap
            delta_hat = _prefix_perturbation_delta(losses_T, prefix_cumsum, chosen_b, len(T))
            worst_shock_hat = selected_history_worst_case_shock(len(T), chosen_b, H_k) if use_oracle_safe_prefix else worst_case_stationarity_shock(len(T), chosen_b, G_l)
            shock_hat = stationarity_shock(
                logistic_per_sample_loss_subgradients(X[T_idx], y[T_idx], w, lam, kappa),
                logistic_per_sample_loss_subgradients(X[prefix[:chosen_b]], y[prefix[:chosen_b]], w, lam, kappa),
            )
            if use_oracle_safe_prefix:
                T_union_diag = np.concatenate([T_idx, prefix[:chosen_b].astype(int)])
                _, _, next_residual, _ = oracle_quantities(T_union_diag)
            shock_values.append(float(shock_hat))
            shock_fractions.append(float(current_shock_fraction))
        else:
            mean_T_loss = float(np.mean(losses_T)) if losses_T.size else 0.0
            first_prefix_loss = float(prefix_losses[0]) if prefix_losses.size else 0.0
            target = float(pafo_alpha) * max(
                mean_T_loss,
                first_prefix_loss,
                float(pafo_tau_floor),
            )


            chosen_b = local_cap
            delta_hat = _prefix_perturbation_delta(losses_T, prefix_cumsum, chosen_b, len(T))
            for b in range(1, local_cap + 1):
                db = _prefix_perturbation_delta(losses_T, prefix_cumsum, b, len(T))
                if db >= target:
                    chosen_b = b
                    delta_hat = db
                    break

        new = prefix[:chosen_b]
        assert np.array_equal(new, rem_ordered[:new.size])
        if new.size <= 0:
            if use_oracle_safe_prefix:
                termination_reason = "optimization_failure_no_certified_growth"
                certified_run = False
            break

        T_next = np.concatenate([T_idx, new.astype(int)])
        obj_before = logistic_dro_objective(X[T_next], y[T_next], w, lam, kappa, rho)


        T.extend(new.astype(int).tolist())
        in_T[new] = True
        if use_adaptive_shock or use_residual_budget or use_oracle_safe_prefix:
            adaptive_trace.append({
                "outer_iter": int(stats.outer_iters),
                "active_size_before": int(T_idx.size),
                "active_size_after": int(T_idx.size + new.size),
                "batch_size": int(new.size),
                "G_loss": float(G_l),
                "selected_loss_grad_norm": float(np.linalg.norm(g_T_loss)) if use_oracle_safe_prefix else float("nan"),
                "H_k": float(H_k) if use_oracle_safe_prefix else float("nan"),
                "violating_remaining_count": int(rem_ordered.size) if use_oracle_safe_prefix else -1,
                "residual_pre": float(residual_pre),
                "residual_post": float(residual),
                "r_pre": float(residual_pre),
                "r_post": float(residual),
                "target_residual_band": float(target_residual_band) if (use_residual_budget or use_oracle_safe_prefix) else float("nan"),
                "Gamma_k_plus_1": float(target_residual_band) if use_oracle_safe_prefix else float("nan"),
                "s_k": float(current_shock_fraction),
                "sigma_budget": float(sigma_k),
                "sigma_k": float(sigma_k),
                "gate_threshold": float(gate_threshold),
                "one_point_required_shock": float(one_point_required) if use_oracle_safe_prefix else float("nan"),
                "one_point_gate_satisfied": bool(gate_satisfied) if use_oracle_safe_prefix else False,
                "safe_cap_theory": int(cap_theory) if use_oracle_safe_prefix else -1,
                "safe_cap_after_resource_limits": int(local_cap) if use_oracle_safe_prefix else -1,
                "batch_cap_theory": int(cap_theory),
                "batch_cap_engineering": int(local_cap),
                "batch_size_actual": int(new.size),
                "B_cap": int(local_cap),
                "inner_steps": int(steps_done),
                "J_max_hit": bool(steps_done >= max_steps),
                "gate_satisfied": bool(gate_satisfied),
                "gate_failure": bool(not gate_satisfied),
                "delta_value": float(delta_hat),
                "objective_perturbation": float(delta_hat),
                "realized_stationarity_shock": float(shock_hat),
                "worst_case_stationarity_shock": float(worst_shock_hat),
                "selected_history_shock_envelope": float(worst_shock_hat) if use_oracle_safe_prefix else float("nan"),
                "shock_certified_realized": bool(shock_hat <= sigma_k + 1e-12),
                "shock_certified_worst_case": bool(worst_shock_hat <= sigma_k + 1e-12),
                "realized_le_envelope": bool(shock_hat <= worst_shock_hat + 1e-12) if use_oracle_safe_prefix else False,
                "envelope_le_budget": bool(worst_shock_hat <= sigma_k + 1e-12) if use_oracle_safe_prefix else False,
                "next_warmstart_oracle_residual": float(next_residual) if use_oracle_safe_prefix else float("nan"),
                "next_residual_le_target": bool(next_residual <= target_residual_band + 1e-12) if use_oracle_safe_prefix else False,
                "shock_tightness_ratio": float(shock_hat / max(worst_shock_hat, 1e-12)),
                "realized_sigma": float(shock_hat),
                "max_score_before_growth": float(max_remaining_score),
                "tau_stop": float(tau),
                "growth_certified": bool(gate_satisfied and worst_shock_hat <= sigma_k + 1e-12),
                "termination_reason": "",
                "p2l_stop_satisfied": False,
                "certified_run": bool(use_oracle_safe_prefix),
                "status": "grew",
            })


        if not use_gradient_shock:
            ts = time.perf_counter()
            M = T_next.size
            for _ in range(int(K_inner)):
                size = min(int(inner_batch_size), M)
                pick = rng.integers(0, M, size=size)
                idx = T_next[pick]
                eta = float(eta0) / math.sqrt(step_counter + 1.0)
                step_counter += 1
                w, lam = projected_minibatch_step(w, lam, X[idx], y[idx], kappa, rho, eta, w_radius, lambda_cap, joint_radius)
            stats.solve_time += time.perf_counter() - ts

        obj_after = logistic_dro_objective(X[T_next], y[T_next], w, lam, kappa, rho)
        selected_progress = max(0.0, float(obj_before - obj_after))
        selected_ratio = float(selected_progress / max(float(delta_hat), float(selected_trust_eps)))
        ratios.append(selected_ratio)
        batch_sizes.append(int(chosen_b))


        if not use_gradient_shock:
            if selected_ratio < trust_eta_low:
                batch_cap = max(1, int(math.ceil(batch_cap * trust_shrink)))
            elif selected_ratio > trust_eta_high:
                batch_cap = min(int(max_batch_absolute), int(max(batch_cap + 1, math.ceil(batch_cap * trust_grow))))


    T_idx = np.asarray(T, dtype=int)
    if final_polish_steps > 0 and T_idx.size > 0:
        ts = time.perf_counter()
        M = T_idx.size
        for t in range(int(final_polish_steps)):
            size = min(int(final_polish_batch), M)
            pick = rng.integers(0, M, size=size)
            idx = T_idx[pick]
            eta = float(final_polish_eta0) / math.sqrt(t + 1.0)
            w, lam = projected_minibatch_step(w, lam, X[idx], y[idx], kappa, rho, eta, w_radius, lambda_cap, joint_radius)
        stats.polish_time = time.perf_counter() - ts
        stats.solve_time += stats.polish_time

    if ray_polish and T_idx.size > 0 and np.linalg.norm(w) > 1e-12:
        ts = time.perf_counter()
        w, lam, alpha_star, _ray_obj = ray_polish_logistic(
            w, lam, X[T_idx], y[T_idx], kappa, rho,
            alpha_max=ray_polish_alpha_max,
            tol=ray_polish_tol,
            max_outer_iter=ray_polish_outer_iter,
            max_inner_iter=ray_polish_inner_iter,
        )
        stats.ray_time = time.perf_counter() - ts
        stats.ray_alpha = float(alpha_star)
        stats.ray_lam = float(lam)
        stats.polish_time += stats.ray_time
        stats.solve_time += stats.ray_time

    obj = logistic_dro_objective(X, y, w, lam, kappa, rho)
    stats.total_time = time.perf_counter() - t0
    stats.avg_batch = float(np.mean(batch_sizes)) if batch_sizes else 0.0
    stats.median_trust_ratio = float(np.median(ratios)) if ratios else float("nan")
    stats.avg_shock_fraction = float(np.mean(shock_fractions)) if shock_fractions else float("nan")
    stats.avg_stationarity_shock = float(np.mean(shock_values)) if shock_values else float("nan")
    stats.max_stationarity_shock = float(np.max(shock_values)) if shock_values else float("nan")
    stats.avg_stationarity_residual = float(np.mean(residual_values)) if residual_values else float("nan")
    stats.stationarity_gate_failures = int(gate_failures)
    stats.avg_inner_steps = float(np.mean(inner_steps_used)) if inner_steps_used else float("nan")
    stats.adaptive_trace = adaptive_trace
    stats.termination_reason = termination_reason
    stats.p2l_stop_satisfied = bool(p2l_stop_satisfied)
    stats.certified_run = bool(certified_run)
    stats.correction_optimizer = correction_optimizer_name
    stats.proximal_eta = float(bundle_config.proximal_eta) if use_proximal_bundle else float("nan")
    stats.bundle_serious_steps = int(bundle_serious_steps)
    stats.bundle_null_steps = int(bundle_null_steps)
    stats.bundle_iterations = int(bundle_iterations)
    stats.bundle_master_iterations = int(bundle_master_iterations)
    stats.bundle_exact_selected_evaluations = int(bundle_exact_evals)
    stats.bundle_transport_cuts = int(bundle_transport_cuts)
    stats.bundle_transport_evaluations = int(bundle_transport_evals)
    stats.bundle_master_failures = int(bundle_master_failures)
    stats.bundle_oracle_gate_stalls = int(bundle_oracle_gate_stalls)
    stats.bundle_final_size = int(len(bundle_state.cuts)) if bundle_state is not None else 0
    stats.bundle_last_master_gap = float(bundle_last_gap)
    stats.bundle_last_model_error = float(bundle_last_model_error)
    stats.bundle_last_displacement_norm = float(bundle_last_displacement)
    stats.bundle_selected_eval_time = float(bundle_selected_eval_time)
    stats.bundle_master_time = float(bundle_master_time)
    stats.bundle_transport_time = float(bundle_transport_time)
    stats.bundle_projection_time = float(bundle_projection_time)
    return w, float(lam), T_idx, obj, stats

def pafo_select_cvxpy_polish(
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    selector_kwargs: dict,
    solver_preference: str = "MOSEK",
    seed: int = 0,
) -> tuple[np.ndarray, float, np.ndarray, float, TimerStats]:
    stats = TimerStats()
    t0 = time.perf_counter()
    ta = time.perf_counter()
    w_sel, lam_sel, T_idx, _obj_sel, st_sel = p2l_projected_trust_region_logistic(
        X, y, kappa=kappa, rho=rho, seed=seed, final_polish_steps=0,
        ray_polish=False, **selector_kwargs
    )
    stats.active_time = time.perf_counter() - ta
    w, lam, _objT, st = solve_full_cvxpy(X[T_idx], y[T_idx], kappa, rho, solver_preference=solver_preference)
    stats.solve_time = st.solve_time
    stats.solve_calls = st.solve_calls
    stats.solver = st.solver
    obj = logistic_dro_objective(X, y, w, lam, kappa, rho)
    stats.outer_iters = st_sel.outer_iters
    stats.avg_batch = st_sel.avg_batch
    stats.median_trust_ratio = st_sel.median_trust_ratio
    stats.total_time = time.perf_counter() - t0
    return w, float(lam), T_idx, obj, stats


def load_letter_pair(
    positive_letter: str = "I",
    negative_letter: str = "J",
    data_path: Optional[str] = None,
    use_official_order_split: bool = True,
    train_size: int = 16_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    positive_letter = str(positive_letter).upper()
    negative_letter = str(negative_letter).upper()
    if positive_letter == negative_letter:
        raise ValueError("positive_letter and negative_letter must differ")

    candidates = []
    if data_path is not None:
        candidates.append(Path(data_path))
    script_dir = Path(__file__).resolve().parent
    candidates.extend([
        script_dir / "letter-recognition.data",
        script_dir / "letter+recognition" / "letter-recognition.data",
        script_dir / "letter" / "letter-recognition.data",
        Path.cwd() / "letter-recognition.data",
    ])

    local_path = next((q for q in candidates if q.exists()), None)
    if local_path is None:
        raise FileNotFoundError("No local LETTER data found. Configure dataset.local_path in pafo_dro.")
    print(f"Loading local LETTER data from: {local_path}")

    labels: list[str] = []
    rows: list[list[float]] = []
    with open(local_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if not parts or len(parts) < 17:
                continue
            labels.append(parts[0].upper())
            rows.append([float(v) for v in parts[1:17]])

    X_all = np.asarray(rows, dtype=np.float64)
    labels_all = np.asarray(labels)
    if X_all.ndim != 2 or X_all.shape[1] != 16:
        raise ValueError(f"Expected LETTER feature matrix with 16 columns, got shape={X_all.shape}")

    if use_official_order_split:
        split = int(min(max(1, train_size), X_all.shape[0] - 1))
        train_indices_all = np.arange(0, split)
        test_indices_all = np.arange(split, X_all.shape[0])
    else:

        rng = np.random.default_rng(0)
        perm = rng.permutation(X_all.shape[0])
        split = int(0.8 * X_all.shape[0])
        train_indices_all = perm[:split]
        test_indices_all = perm[split:]

    train_mask = np.isin(labels_all[train_indices_all], [positive_letter, negative_letter])
    test_mask = np.isin(labels_all[test_indices_all], [positive_letter, negative_letter])
    train_idx = train_indices_all[train_mask]
    test_idx = test_indices_all[test_mask]

    X_train_raw = X_all[train_idx]
    X_test_raw = X_all[test_idx]
    y_train_letters = labels_all[train_idx]
    y_test_letters = labels_all[test_idx]
    y_train = np.where(y_train_letters == positive_letter, 1.0, -1.0).astype(np.float64)
    y_test = np.where(y_test_letters == positive_letter, 1.0, -1.0).astype(np.float64)


    mu = X_train_raw.mean(axis=0)
    sd = X_train_raw.std(axis=0, ddof=0)
    sd[sd == 0.0] = 1.0
    X_train = (X_train_raw - mu) / sd
    X_test = (X_test_raw - mu) / sd

    meta = {
        "dataset": "UCI LETTER Recognition",
        "positive_letter": positive_letter,
        "negative_letter": negative_letter,
        "raw_total": int(X_all.shape[0]),
        "raw_dim": int(X_all.shape[1]),
        "official_train_rows": int(train_indices_all.size),
        "official_test_rows": int(test_indices_all.size),
        "clean_train_pair_size": int(X_train.shape[0]),
        "clean_test_pair_size": int(X_test.shape[0]),
        "train_pos": int(np.sum(y_train == 1.0)),
        "train_neg": int(np.sum(y_train == -1.0)),
        "test_pos": int(np.sum(y_test == 1.0)),
        "test_neg": int(np.sum(y_test == -1.0)),
    }
    return X_train, y_train, X_test, y_test, meta


def _fit_standard_logistic_direction(
    X: np.ndarray,
    y: np.ndarray,
    steps: int = 600,
    lr: float = 0.2,
    l2: float = 1e-3,
) -> np.ndarray:
    w = np.zeros(X.shape[1], dtype=np.float64)
    for t in range(int(steps)):
        m = y * (X @ w)
        coeff = -y * sigmoid_np(-m)
        grad = X.T @ coeff / max(1, X.shape[0]) + float(l2) * w
        eta = float(lr) / math.sqrt(t + 1.0)
        w -= eta * grad
    return w


def apply_training_attack(
    X_train: np.ndarray,
    y_train: np.ndarray,
    mode: str = "gaussian_label_flip",
    gaussian_noise_std: float = 0.5,
    random_label_flip_fraction: float = 0.10,
    boundary_label_flip_fraction: float = 0.10,
    outlier_fraction: float = 0.10,
    outlier_scale: float = 4.0,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    mode = (mode or "clean").lower()
    X = np.asarray(X_train, dtype=np.float64).copy()
    y = np.asarray(y_train, dtype=np.float64).copy()
    n0, d = X.shape
    info = {
        "attack_mode": mode,
        "gaussian_noise_std": 0.0,
        "random_label_flips": 0,
        "boundary_label_flips": 0,
        "outliers_added": 0,
        "original_train_size": int(n0),
    }

    if mode == "clean":
        info["final_train_size"] = int(X.shape[0])
        return X, y, info

    if "gaussian" in mode:
        X += rng.normal(0.0, float(gaussian_noise_std), size=X.shape)
        info["gaussian_noise_std"] = float(gaussian_noise_std)

    if "random_label_flip" in mode or mode == "label_flip":
        num_flip = int(round(float(random_label_flip_fraction) * n0))
        num_flip = max(0, min(n0, num_flip))
        if num_flip > 0:
            flip_idx = rng.choice(n0, size=num_flip, replace=False)
            y[flip_idx] *= -1.0
        info["random_label_flips"] = int(num_flip)

    if "boundary" in mode:
        num_flip = int(round(float(boundary_label_flip_fraction) * n0))
        num_flip = max(0, min(n0, num_flip))
        if num_flip > 0:
            w_clean = _fit_standard_logistic_direction(X_train, y_train)
            margins = y_train * (X_train @ w_clean)
            flip_idx = np.argsort(margins)[:num_flip]
            y[flip_idx] *= -1.0
        info["boundary_label_flips"] = int(num_flip)

    if "outlier" in mode:
        m = int(round(float(outlier_fraction) * n0))
        m = max(0, m)
        if m > 0:
            w_clean = _fit_standard_logistic_direction(X_train, y_train)
            X_out = rng.normal(0.0, float(outlier_scale), size=(m, d))
            y_out = -np.sign(X_out @ w_clean)
            y_out[y_out == 0.0] = rng.choice([-1.0, 1.0], size=int(np.sum(y_out == 0.0)))
            X = np.vstack([X, X_out])
            y = np.concatenate([y, y_out.astype(np.float64)])
        info["outliers_added"] = int(m)
        info["outlier_scale"] = float(outlier_scale)

    info["final_train_size"] = int(X.shape[0])
    info["final_train_pos"] = int(np.sum(y == 1.0))
    info["final_train_neg"] = int(np.sum(y == -1.0))
    return X, y, info

def add_result(results: dict, method: str, rho: float, **kwargs):
    row = {"rho": float(rho)}
    row.update(kwargs)
    results.setdefault(method, []).append(row)


def _series(results: dict, method: str, key: str):
    rows = results.get(method, [])
    return np.array([r["rho"] for r in rows]), np.array([r.get(key, np.nan) for r in rows])


def make_metric_plots(results: dict, methods: list[str], output_dir: str = "dro_logistic_letter_ij_metric_plots"):
    import os
    os.makedirs(output_dir, exist_ok=True)
    specs = [
        ("objective", "Objective", "DRO logistic objective vs rho", "objective_vs_rho.png"),
        ("acc_test", "Test accuracy", "Test accuracy vs rho", "accuracy_vs_rho.png"),
        ("logloss_test", "Test logloss", "Test logloss vs rho", "logloss_vs_rho.png"),
        ("robust_branch_frac", "Robust branch fraction", "Robust branch fraction vs rho", "robust_branch_frac_vs_rho.png"),
        ("margin_lt0_test", "Test error fraction", "Test margin < 0 vs rho", "margin_lt0_vs_rho.png"),
        ("logistic_margin_frac_test", "Logistic margin fraction", "Logistic margin fraction (margin < 1) vs rho", "logistic_margin_frac_vs_rho.png"),
        ("time", "Runtime (s)", "Runtime vs rho", "runtime_vs_rho.png"),
        ("compression", "Compression ratio", "Compression ratio vs rho", "compression_vs_rho.png"),
    ]
    saved = []
    for key, ylabel, title, filename in specs:
        plt.figure(figsize=(7.2, 4.8))
        for method in methods:
            x, yv = _series(results, method, key)
            if x.size == 0 or np.all(np.isnan(yv)):
                continue
            plt.plot(x, yv, marker="o", label=method)
        plt.xscale("log")
        plt.xlabel("rho")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        path = os.path.join(output_dir, filename)
        plt.savefig(path, dpi=180)
        plt.close()
        saved.append(path)
    return saved


def main():
    X_train_clean, y_train_clean, X_test, y_test, data_meta = load_letter_pair(positive_letter="I", negative_letter="J")


    attack_mode = "gaussian_boundary_label_flip"
    gaussian_noise_std = 0.5
    random_label_flip_fraction = 0.10
    boundary_label_flip_fraction = 0.10
    outlier_fraction = 0.10
    outlier_scale = 4.0
    attack_seed = 123

    X_train, y_train, attack_info = apply_training_attack(
        X_train_clean, y_train_clean,
        mode=attack_mode,
        gaussian_noise_std=gaussian_noise_std,
        random_label_flip_fraction=random_label_flip_fraction,
        boundary_label_flip_fraction=boundary_label_flip_fraction,
        outlier_fraction=outlier_fraction,
        outlier_scale=outlier_scale,
        seed=attack_seed,
    )

    N_train, d = X_train.shape
    N_test = X_test.shape[0]

    kappa = 0.5
    rho_values = np.logspace(-4, -1, 7)


    tau = 1e-3
    stop_quantile = 0.995
    logit_score_mode = "hybrid"
    max_active_ratio = 0.50

    solver_pref = "MOSEK"
    coreset_ratio = 0.15
    coreset_seed = 0


    p2l_add_batch = 512
    p2l_max_add = int(math.ceil(max_active_ratio * N_train))


    pafo_active_ratio = 0.50
    pafo_max_add = int(math.ceil(pafo_active_ratio * N_train))

    selector_kwargs = dict(
        tau=tau,
        stop_quantile=stop_quantile,
        max_add=pafo_max_add,
        max_active_ratio=pafo_active_ratio,
        score_mode="hybrid",
        K_inner=4,
        eta0=0.05,
        inner_batch_size=128,


        candidate_batch_sizes=(),
        batch_cap_init=128,
        max_batch_absolute=128,
        max_batch_fraction_of_T=0.25,
        perturbation_target=1.0e-2,
        selected_trust_eps=1.0e-12,
        stop_rule="max",
        trust_eta_low=0.25,
        trust_eta_high=0.75,
        trust_shrink=0.5,
        trust_grow=1.5,
        bootstrap_outer_iters=1,
        bootstrap_batch=32,
        warm_start_mode="standard_logistic",
        warm_start_steps=250,
        warm_start_lr=0.25,
        bootstrap_strategy="top_prefix",
    )

    coreset_projected_steps = 3000
    coreset_projected_batch = 512
    coreset_projected_eta0 = 0.25

    print("\n===== DRO Logistic Regression / UCI LETTER I vs J =====")
    print(f"Dataset={data_meta['dataset']}, pair={data_meta['positive_letter']} (+1) vs {data_meta['negative_letter']} (-1)")
    print(f"Raw LETTER data: total={data_meta['raw_total']}, d={data_meta['raw_dim']}; official split={data_meta['official_train_rows']}/{data_meta['official_test_rows']}")
    print(f"Clean pair split: train={data_meta['clean_train_pair_size']} (pos={data_meta['train_pos']}, neg={data_meta['train_neg']}), "
          f"test={data_meta['clean_test_pair_size']} (pos={data_meta['test_pos']}, neg={data_meta['test_neg']})")
    print(f"Training attack={attack_info['attack_mode']}; final train size={N_train}, d={d}; "
          f"Gaussian std={attack_info.get('gaussian_noise_std', 0.0)}, "
          f"random flips={attack_info.get('random_label_flips', 0)}, "
          f"boundary flips={attack_info.get('boundary_label_flips', 0)}, "
          f"outliers={attack_info.get('outliers_added', 0)}")
    print("Evaluation: corrupted/attacked training set -> clean held-out LETTER I/J test set")
    print("Formulation: min rho*lambda + mean_i s_i, with logloss and robust-flipped-logloss constraints")
    print(f"kappa={kappa}, rho grid={rho_values}")
    print(f"Exact P2L score: {logit_score_mode} score, tau={tau}, stop_quantile={stop_quantile}, max_active_ratio={max_active_ratio}")
    print(f"Preference-compatible PAFO: score={selector_kwargs['score_mode']}, active_ratio={pafo_active_ratio:.3f}, bootstrap={selector_kwargs['bootstrap_batch']}, K_inner={selector_kwargs['K_inner']}, final_polish_steps=40, perturbation_target={selector_kwargs['perturbation_target']}")
    print(f"Coreset baselines: ratio={coreset_ratio:.3f}, solver={solver_pref}")
    print(f"Solver-free coreset baselines: projected steps={coreset_projected_steps}, batch={coreset_projected_batch}\n")

    methods = [
        "Full-CVXPy",
        "UNISAMP+CVXPy",
        "DUALCORE-logit+CVXPy",
        "UNISAMP+Projected",
        "DUALCORE-logit+Projected",
        "P2L+CVXPy-Logit",
        "PAFO-Pref+Grad+TR+Ray-Logit",
        "PAFO-select+CVXPy-polish",
    ]
    results: dict[str, list[dict]] = {m: [] for m in methods}

    for rho in rho_values:
        print(f"================ rho = {rho:.6g} ================")


        w1, lam1, obj1, st1 = solve_full_cvxpy(X_train, y_train, kappa, rho, solver_preference=solver_pref)
        acc1 = accuracy(X_test, y_test, w1)
        ll1 = standard_logloss(X_test, y_test, w1)
        br1 = robust_branch_fraction(X_train, y_train, w1, lam1, kappa)
        err1 = margin_violation_fraction(X_test, y_test, w1, threshold=0.0)
        lowm1 = logistic_margin_fraction(X_test, y_test, w1, threshold=1.0)
        print(f"[Full-CVXPy] obj={obj1:.6e} ||w||={np.linalg.norm(w1):.3e} lam={lam1:.3e} "
              f"acc={acc1:.4f} logloss={ll1:.4f} robust_branch={br1:.3f} err={err1:.3f} log_margin<1={lowm1:.3f} "
              f"time={st1.total_time:.3f}s (solve={st1.solve_time:.3f}s, solver={st1.solver})")
        add_result(results, "Full-CVXPy", rho, objective=obj1, acc_test=acc1, logloss_test=ll1,
                   robust_branch_frac=br1, margin_lt0_test=err1, margin_lt1_test=lowm1, logistic_margin_frac_test=lowm1, time=st1.total_time, compression=1.0)


        C_uni, W_uni, st_c_uni = make_uniform_coreset(N_train, coreset_ratio, seed=coreset_seed)
        w_u, lam_u, _obj_u_weighted, st_u = solve_weighted_cvxpy(X_train[C_uni], y_train[C_uni], W_uni, kappa, rho, solver_preference=solver_pref)
        obj_u = logistic_dro_objective(X_train, y_train, w_u, lam_u, kappa, rho)
        time_u = st_c_uni.construct_time + st_u.solve_time
        acc_u = accuracy(X_test, y_test, w_u)
        ll_u = standard_logloss(X_test, y_test, w_u)
        br_u = robust_branch_fraction(X_train, y_train, w_u, lam_u, kappa)
        erru = margin_violation_fraction(X_test, y_test, w_u, threshold=0.0)
        lowmu = logistic_margin_fraction(X_test, y_test, w_u, threshold=1.0)
        print(f"[UNISAMP+CVXPy] obj={obj_u:.6e} |C|={C_uni.size:5d} ({C_uni.size/N_train:.3f}) "
              f"||w||={np.linalg.norm(w_u):.3e} lam={lam_u:.3e} acc={acc_u:.4f} logloss={ll_u:.4f} "
              f"robust_branch={br_u:.3f} err={erru:.3f} log_margin<1={lowmu:.3f} time={time_u:.3f}s (construct={st_c_uni.construct_time:.3f}s, solve={st_u.solve_time:.3f}s, solver={st_u.solver})")
        add_result(results, "UNISAMP+CVXPy", rho, objective=obj_u, acc_test=acc_u, logloss_test=ll_u,
                   robust_branch_frac=br_u, margin_lt0_test=erru, margin_lt1_test=lowmu, logistic_margin_frac_test=lowmu, time=time_u, compression=C_uni.size/N_train)


        C_dual, W_dual, st_c_dual, info_dual = make_paper_dualcore_logistic_coreset(
            X_train, y_train, kappa, rho, coreset_ratio, solver_preference=solver_pref, seed=coreset_seed
        )
        w_d, lam_d, _obj_d_weighted, st_d = solve_weighted_cvxpy(X_train[C_dual], y_train[C_dual], W_dual, kappa, rho, solver_preference=solver_pref)
        obj_d = logistic_dro_objective(X_train, y_train, w_d, lam_d, kappa, rho)
        time_d = st_c_dual.construct_time + st_d.solve_time
        acc_d = accuracy(X_test, y_test, w_d)
        ll_d = standard_logloss(X_test, y_test, w_d)
        br_d = robust_branch_fraction(X_train, y_train, w_d, lam_d, kappa)
        errd = margin_violation_fraction(X_test, y_test, w_d, threshold=0.0)
        lowmd = logistic_margin_fraction(X_test, y_test, w_d, threshold=1.0)
        print(f"[DUALCORE-logit+CVXPy] obj={obj_d:.6e} |C|={C_dual.size:5d} ({C_dual.size/N_train:.3f}) "
              f"||w||={np.linalg.norm(w_d):.3e} lam={lam_d:.3e} acc={acc_d:.4f} logloss={ll_d:.4f} "
              f"robust_branch={br_d:.3f} err={errd:.3f} log_margin<1={lowmd:.3f} time={time_d:.3f}s "
              f"(construct={st_c_dual.construct_time:.3f}s, anchor={st_c_dual.anchor_time:.3f}s, "
              f"layer={st_c_dual.layer_time:.3f}s, solve={st_d.solve_time:.3f}s, solver={st_d.solver})")
        add_result(results, "DUALCORE-logit+CVXPy", rho, objective=obj_d, acc_test=acc_d, logloss_test=ll_d,
                   robust_branch_frac=br_d, margin_lt0_test=errd, margin_lt1_test=lowmd, logistic_margin_frac_test=lowmd, time=time_d, compression=C_dual.size/N_train)


        w_pu, lam_pu, _obj_pu_weighted, st_pu = projected_weighted_optimizer(
            X_train[C_uni], y_train[C_uni], W_uni, kappa, rho,
            steps=coreset_projected_steps, batch_size=coreset_projected_batch,
            eta0=coreset_projected_eta0, seed=coreset_seed,
        )
        obj_pu = logistic_dro_objective(X_train, y_train, w_pu, lam_pu, kappa, rho)
        time_pu = st_c_uni.construct_time + st_pu.solve_time
        acc_pu = accuracy(X_test, y_test, w_pu)
        ll_pu = standard_logloss(X_test, y_test, w_pu)
        br_pu = robust_branch_fraction(X_train, y_train, w_pu, lam_pu, kappa)
        errpu = margin_violation_fraction(X_test, y_test, w_pu, threshold=0.0)
        lowmpu = logistic_margin_fraction(X_test, y_test, w_pu, threshold=1.0)
        print(f"[UNISAMP+Projected] obj={obj_pu:.6e} |C|={C_uni.size:5d} ({C_uni.size/N_train:.3f}) "
              f"||w||={np.linalg.norm(w_pu):.3e} lam={lam_pu:.3e} acc={acc_pu:.4f} logloss={ll_pu:.4f} "
              f"robust_branch={br_pu:.3f} err={errpu:.3f} log_margin<1={lowmpu:.3f} time={time_pu:.3f}s (construct={st_c_uni.construct_time:.3f}s, solve={st_pu.solve_time:.3f}s, steps={coreset_projected_steps})")
        add_result(results, "UNISAMP+Projected", rho, objective=obj_pu, acc_test=acc_pu, logloss_test=ll_pu,
                   robust_branch_frac=br_pu, margin_lt0_test=errpu, margin_lt1_test=lowmpu, logistic_margin_frac_test=lowmpu, time=time_pu, compression=C_uni.size/N_train)


        w_pd, lam_pd, _obj_pd_weighted, st_pd = projected_weighted_optimizer(
            X_train[C_dual], y_train[C_dual], W_dual, kappa, rho,
            steps=coreset_projected_steps, batch_size=coreset_projected_batch,
            eta0=coreset_projected_eta0, seed=coreset_seed + 101,
        )
        obj_pd = logistic_dro_objective(X_train, y_train, w_pd, lam_pd, kappa, rho)
        time_pd = st_c_dual.construct_time + st_pd.solve_time
        acc_pd = accuracy(X_test, y_test, w_pd)
        ll_pd = standard_logloss(X_test, y_test, w_pd)
        br_pd = robust_branch_fraction(X_train, y_train, w_pd, lam_pd, kappa)
        errpd = margin_violation_fraction(X_test, y_test, w_pd, threshold=0.0)
        lowmpd = logistic_margin_fraction(X_test, y_test, w_pd, threshold=1.0)
        print(f"[DUALCORE-logit+Projected] obj={obj_pd:.6e} |C|={C_dual.size:5d} ({C_dual.size/N_train:.3f}) "
              f"||w||={np.linalg.norm(w_pd):.3e} lam={lam_pd:.3e} acc={acc_pd:.4f} logloss={ll_pd:.4f} "
              f"robust_branch={br_pd:.3f} err={errpd:.3f} log_margin<1={lowmpd:.3f} time={time_pd:.3f}s (construct={st_c_dual.construct_time:.3f}s, solve={st_pd.solve_time:.3f}s, steps={coreset_projected_steps})")
        add_result(results, "DUALCORE-logit+Projected", rho, objective=obj_pd, acc_test=acc_pd, logloss_test=ll_pd,
                   robust_branch_frac=br_pd, margin_lt0_test=errpd, margin_lt1_test=lowmpd, logistic_margin_frac_test=lowmpd, time=time_pd, compression=C_dual.size/N_train)


        w2, lam2, T2, obj2, st2 = p2l_cvxpy_logistic(
            X_train, y_train, kappa, rho, tau=tau, add_batch=p2l_add_batch,
            max_add=p2l_max_add, max_active_ratio=max_active_ratio, score_mode=logit_score_mode,
            stop_quantile=stop_quantile, solver_preference=solver_pref, seed=coreset_seed,
        )
        acc2 = accuracy(X_test, y_test, w2)
        ll2 = standard_logloss(X_test, y_test, w2)
        br2 = robust_branch_fraction(X_train, y_train, w2, lam2, kappa)
        err2 = margin_violation_fraction(X_test, y_test, w2, threshold=0.0)
        lowm2 = logistic_margin_fraction(X_test, y_test, w2, threshold=1.0)
        print(f"[P2L+CVXPy-Logit] obj={obj2:.6e} |T|={T2.size:5d} ({T2.size/N_train:.3f}) "
              f"||w||={np.linalg.norm(w2):.3e} lam={lam2:.3e} acc={acc2:.4f} logloss={ll2:.4f} "
              f"robust_branch={br2:.3f} err={err2:.3f} log_margin<1={lowm2:.3f} time={st2.total_time:.3f}s (iters={st2.outer_iters}, solve={st2.solve_time:.3f}s, solver={st2.solver or solver_pref})")
        add_result(results, "P2L+CVXPy-Logit", rho, objective=obj2, acc_test=acc2, logloss_test=ll2,
                   robust_branch_frac=br2, margin_lt0_test=err2, margin_lt1_test=lowm2, logistic_margin_frac_test=lowm2, time=st2.total_time, compression=T2.size/N_train)


        w3, lam3, T3, obj3, st3 = p2l_projected_trust_region_logistic(
            X_train, y_train, kappa, rho, seed=coreset_seed, final_polish_steps=40,
            final_polish_batch=1024, final_polish_eta0=0.01,
            ray_polish=True, ray_polish_alpha_max=100.0,
            ray_polish_tol=1e-4, ray_polish_outer_iter=60, ray_polish_inner_iter=50,
            **selector_kwargs
        )
        acc3 = accuracy(X_test, y_test, w3)
        ll3 = standard_logloss(X_test, y_test, w3)
        br3 = robust_branch_fraction(X_train, y_train, w3, lam3, kappa)
        err3 = margin_violation_fraction(X_test, y_test, w3, threshold=0.0)
        lowm3 = logistic_margin_fraction(X_test, y_test, w3, threshold=1.0)
        print(f"[PAFO-Pref+Grad+TR+Ray-Logit] obj={obj3:.6e} |T|={T3.size:5d} ({T3.size/N_train:.3f}) "
              f"||w||={np.linalg.norm(w3):.3e} lam={lam3:.3e} acc={acc3:.4f} logloss={ll3:.4f} "
              f"robust_branch={br3:.3f} err={err3:.3f} log_margin<1={lowm3:.3f} time={st3.total_time:.3f}s "
              f"(iters={st3.outer_iters}, avg_b={st3.avg_batch:.1f}, med_ratio={st3.median_trust_ratio:.2f}, "
              f"score_time={st3.score_time:.3f}s, solve={st3.solve_time:.3f}s, polish={st3.polish_time:.3f}s, "
              f"ray={st3.ray_time:.3f}s, alpha={st3.ray_alpha:.3e})")
        add_result(results, "PAFO-Pref+Grad+TR+Ray-Logit", rho, objective=obj3, acc_test=acc3, logloss_test=ll3,
                   robust_branch_frac=br3, margin_lt0_test=err3, margin_lt1_test=lowm3, logistic_margin_frac_test=lowm3, time=st3.total_time, compression=T3.size/N_train)


        w4, lam4, T4, obj4, st4 = pafo_select_cvxpy_polish(
            X_train, y_train, kappa, rho, selector_kwargs=selector_kwargs,
            solver_preference=solver_pref, seed=coreset_seed,
        )
        acc4 = accuracy(X_test, y_test, w4)
        ll4 = standard_logloss(X_test, y_test, w4)
        br4 = robust_branch_fraction(X_train, y_train, w4, lam4, kappa)
        err4 = margin_violation_fraction(X_test, y_test, w4, threshold=0.0)
        lowm4 = logistic_margin_fraction(X_test, y_test, w4, threshold=1.0)
        print(f"[PAFO-select+CVXPy-polish] obj={obj4:.6e} |C|={T4.size:5d} ({T4.size/N_train:.3f}) "
              f"||w||={np.linalg.norm(w4):.3e} lam={lam4:.3e} acc={acc4:.4f} logloss={ll4:.4f} "
              f"robust_branch={br4:.3f} err={err4:.3f} log_margin<1={lowm4:.3f} time={st4.total_time:.3f}s "
              f"(active={st4.active_time:.3f}s, solve={st4.solve_time:.3f}s, solver={st4.solver})")
        add_result(results, "PAFO-select+CVXPy-polish", rho, objective=obj4, acc_test=acc4, logloss_test=ll4,
                   robust_branch_frac=br4, margin_lt0_test=err4, margin_lt1_test=lowm4, logistic_margin_frac_test=lowm4, time=st4.total_time, compression=T4.size/N_train)
        print("")

    saved = make_metric_plots(results, methods)
    print("Saved metric plots:")
    for p in saved:
        print("  " + p)


if __name__ == "__main__":
    main()
