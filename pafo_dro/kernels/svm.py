
import time
import heapq
from dataclasses import dataclass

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


mnist = None


def dro_slack_all_with_robust(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, kappa: float) -> np.ndarray:
    m = y * (X @ w)
    a = 1.0 - m
    b = 1.0 + m - kappa * lam
    return np.maximum(0.0, np.maximum(a, b))


def dro_objective_value(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, kappa: float, rho: float) -> float:
    s = dro_slack_all_with_robust(X, y, w, lam, kappa)
    return float(rho * lam + np.mean(s))


def perturbation_scale_local_from_sorted_slacks(
    sorted_remaining_slacks: np.ndarray,
    mean_T_slack: float,
    m_T: int,
    b: int,
) -> float:
    if b <= 0 or sorted_remaining_slacks.size == 0:
        return 0.0
    b = min(int(b), int(sorted_remaining_slacks.size))
    mean_b = float(np.mean(sorted_remaining_slacks[:b]))
    return float((b / (m_T + b)) * max(0.0, mean_b - mean_T_slack))


def theoretical_subgradient_error_proxy(
    X: np.ndarray,
    kappa: float,
    rho: float,
    K_fixed: int,
    lam_cap: float | None = None,
    scale: float = 1.0,
) -> float:
    if K_fixed <= 0:
        raise ValueError('K_fixed must be positive.')
    if lam_cap is None:
        lam_cap = 1.0 / max(rho, 1e-12)

    D = 2.0 * np.sqrt(2.0) * float(lam_cap)
    R_x = float(np.max(np.linalg.norm(X, axis=1)))
    G = float(np.sqrt(R_x**2 + (rho + kappa)**2))
    return float(scale * D * G / np.sqrt(float(K_fixed)))


def predict_linear(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    scores = X @ w
    yhat = np.sign(scores)
    yhat[yhat == 0] = 1.0
    return yhat


def union_metric(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    scores = X @ w
    hinge = np.maximum(0.0, 1.0 - y * scores)
    slack_mask = (hinge > 1e-4)
    y_pred = np.sign(scores)
    y_pred[y_pred == 0] = 1.0
    err_mask = (y_pred != y)
    return float(np.mean(slack_mask | err_mask))

def fit_boundary_reference_hinge_sgd(
    X: np.ndarray,
    y: np.ndarray,
    steps: int = 800,
    batch_size: int = 1024,
    lr0: float = 0.2,
    l2: float = 1e-4,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    if n == 0:
        return w

    bsz = min(int(batch_size), n)
    for t in range(int(steps)):
        idx = rng.integers(0, n, size=bsz)
        Xb = X[idx]
        yb = y[idx]
        margin = yb * (Xb @ w)
        active = margin < 1.0
        grad = float(l2) * w
        if np.any(active):
            grad -= (yb[active] @ Xb[active]) / max(1, bsz)
        lr = float(lr0) / np.sqrt(t + 1.0)
        w -= lr * grad
    return w


def apply_training_corruption(
    X: np.ndarray,
    y: np.ndarray,
    gaussian_noise_std: float = 0.0,
    random_label_flip_fraction: float = 0.0,
    boundary_label_flip_fraction: float = 0.0,
    seed: int = 0,
    boundary_reference_steps: int = 800,
) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    X_clean = np.asarray(X, dtype=np.float64)
    y_clean = np.asarray(y, dtype=np.float64)
    X_corrupt = X_clean.copy()
    y_corrupt = y_clean.copy()

    random_label_flip_fraction = float(random_label_flip_fraction)
    boundary_label_flip_fraction = float(boundary_label_flip_fraction)
    for name, frac in [
        ("random_label_flip_fraction", random_label_flip_fraction),
        ("boundary_label_flip_fraction", boundary_label_flip_fraction),
    ]:
        if frac < 0.0 or frac > 1.0:
            raise ValueError(f"{name} must be in [0, 1].")


    n_boundary = int(round(boundary_label_flip_fraction * y_corrupt.shape[0]))
    boundary_flip_idx = np.array([], dtype=int)
    boundary_ref_acc = float("nan")
    if n_boundary > 0:
        w_ref = fit_boundary_reference_hinge_sgd(
            X_clean,
            y_clean,
            steps=boundary_reference_steps,
            batch_size=1024,
            lr0=0.2,
            l2=1e-4,
            seed=seed + 17,
        )
        ref_pred = predict_linear(X_clean, w_ref)
        boundary_ref_acc = float(np.mean(ref_pred == y_clean))
        margins = y_clean * (X_clean @ w_ref)

        boundary_flip_idx = np.argsort(margins)[:n_boundary].astype(int)
        y_corrupt[boundary_flip_idx] *= -1.0


    n_random = int(round(random_label_flip_fraction * y_corrupt.shape[0]))
    random_flip_idx = np.array([], dtype=int)
    if n_random > 0:
        protected = np.zeros(y_corrupt.shape[0], dtype=bool)
        protected[boundary_flip_idx] = True
        candidates = np.where(~protected)[0]
        if candidates.size < n_random:
            candidates = np.arange(y_corrupt.shape[0])
        random_flip_idx = rng.choice(candidates, size=n_random, replace=False).astype(int)
        y_corrupt[random_flip_idx] *= -1.0

    gaussian_noise_std = float(gaussian_noise_std)
    if gaussian_noise_std > 0.0:
        X_corrupt += rng.normal(loc=0.0, scale=gaussian_noise_std, size=X_corrupt.shape)

    info = {
        "gaussian_noise_std": gaussian_noise_std,
        "random_label_flip_fraction": random_label_flip_fraction,
        "num_random_label_flips": int(n_random),
        "boundary_label_flip_fraction": boundary_label_flip_fraction,
        "num_boundary_label_flips": int(n_boundary),
        "num_label_flips": int(n_random + n_boundary),
        "boundary_reference_train_acc": float(boundary_ref_acc),
        "seed": int(seed),
    }
    return X_corrupt, y_corrupt, info


@dataclass
class TimerStats:
    total_time: float = 0.0
    construct_time: float = 0.0
    solve_time: float = 0.0
    slack_time: float = 0.0
    select_time: float = 0.0
    outer_iters: int = 0
    solve_calls: int = 0
    batch_sizes: list[int] = None
    trust_ratios: list[float] = None

    def __post_init__(self):
        if self.batch_sizes is None:
            self.batch_sizes = []
        if self.trust_ratios is None:
            self.trust_ratios = []


def solve_full_cvxpy(
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    solver_preference: str = "MOSEK",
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

    margin = X @ w
    constraints = [
        s >= 1 - cp.multiply(y, margin),
        s >= 1 + cp.multiply(y, margin) - kappa * lam,
        cp.norm(w, 2) <= lam,
        s >= 0,
    ]
    if w_radius is not None:
        constraints.append(cp.norm(w, 2) <= float(w_radius))
    if lambda_cap is not None:
        constraints.append(lam <= float(lambda_cap))
    if joint_radius is not None:
        constraints.append(cp.norm(cp.hstack([w, lam]), 2) <= float(joint_radius))
    obj = cp.Minimize(rho * lam + cp.sum(s) / N)
    prob = cp.Problem(obj, constraints)

    t_solve0 = time.perf_counter()
    if solver_preference.upper() == "MOSEK":
        try:
            prob.solve(solver=cp.MOSEK, verbose=False)
        except Exception:
            prob.solve(solver=cp.SCS, verbose=False)
    else:
        prob.solve(solver=cp.SCS, verbose=False)
    stats.solve_time = time.perf_counter() - t_solve0
    stats.solve_calls = 1

    w_val = np.array(w.value).reshape(-1)
    lam_val = float(lam.value) if lam.value is not None else 0.0
    obj_full = dro_objective_value(X, y, w_val, lam_val, kappa, rho)

    stats.total_time = time.perf_counter() - t0
    return w_val, lam_val, obj_full, stats


def dro_weighted_objective_value(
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
    s = dro_slack_all_with_robust(X, y, w, lam, kappa)
    return float(rho * lam + weights @ s)


def make_uniform_coreset(
    n: int,
    coreset_ratio: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, TimerStats]:
    stats = TimerStats()
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    s = int(np.ceil(float(coreset_ratio) * n))
    s = max(1, min(n, s))
    idx = rng.choice(n, size=s, replace=False)
    weights = np.full(s, n / s, dtype=np.float64)
    stats.construct_time = time.perf_counter() - t0
    stats.total_time = stats.construct_time
    return np.asarray(idx, dtype=int), weights, stats


def paper_svm_query_h(
    X: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
    b: float,
    lamb: float,
    gamma: float,
) -> np.ndarray:
    signs = np.where(np.asarray(y).reshape(-1) == 1, 1.0, -1.0)
    z1 = (X @ np.asarray(beta).reshape(-1) - float(b)) * signs
    z1_prime = np.maximum(0.0, 1.0 - z1)
    z2_prime = np.maximum(0.0, 1.0 + z1)
    f1 = z1_prime
    f2 = z2_prime - float(lamb) * float(gamma)
    return np.maximum(f1, f2).reshape(-1)


def paper_cal_sample_base(coreset_size: int, N: int, k: float = 1.0) -> int:
    all_size = 0.0
    for i in range(N + 1):
        all_size += np.power(1.0 + 1.0 / (np.power(2.0, i) * k), 2.0)
    return int(np.floor(float(coreset_size) / max(all_size, 1e-12)))


def paper_svm_coreset2_indices_weights(
    X: np.ndarray,
    y: np.ndarray,
    coreset_size: int,
    beta: np.ndarray,
    b: float,
    lamb: float,
    gamma: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    coreset_size = int(max(1, min(n, coreset_size)))

    f = paper_svm_query_h(X, y, beta, b, lamb, gamma)
    f = np.asarray(f, dtype=np.float64).reshape(-1)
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
        if sample_num_i <= index_i.shape[0]:
            choice = rng.choice(index_i, size=sample_num_i, replace=False)
            sampled_parts.append(choice.astype(int))
            weight_parts.append(np.ones(sample_num_i, dtype=np.float64) * (index_i.shape[0] / sample_num_i))
        else:
            sampled_parts.append(index_i.astype(int))
            weight_parts.append(np.ones(index_i.shape[0], dtype=np.float64))

    used = int(sum(part.size for part in sampled_parts))
    index_0 = np.where(f <= H)[0]
    sample_num_0 = int(max(0, coreset_size - used))
    if sample_num_0 > 0 and index_0.size > 0:
        if sample_num_0 <= index_0.shape[0]:
            choice = rng.choice(index_0, size=sample_num_0, replace=False)
            sampled_parts.append(choice.astype(int))
            weight_parts.append(np.ones(sample_num_0, dtype=np.float64) * (index_0.shape[0] / sample_num_0))
        else:
            sampled_parts.append(index_0.astype(int))
            weight_parts.append(np.ones(index_0.shape[0], dtype=np.float64))

    if len(sampled_parts) == 0:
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


def make_paper_dualcore_svm_coreset(
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    coreset_ratio: float,
    solver_preference: str = "MOSEK",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, TimerStats, dict]:
    stats = TimerStats()
    t_construct0 = time.perf_counter()
    N = X.shape[0]
    coreset_size = int(np.ceil(float(coreset_ratio) * N))
    coreset_size = max(1, min(N, coreset_size))


    C0, W0_counts, st_uniform = make_uniform_coreset(N, coreset_ratio, seed=seed)


    w_anchor, lam_anchor, _obj_anchor, st_anchor = solve_weighted_cvxpy(
        X[C0], y[C0], W0_counts,
        kappa=kappa, rho=rho, solver_preference=solver_preference,
    )


    t_layer0 = time.perf_counter()
    idx, weights_counts = paper_svm_coreset2_indices_weights(
        X, y,
        coreset_size=coreset_size,
        beta=w_anchor,
        b=0.0,
        lamb=lam_anchor,
        gamma=kappa,
        seed=seed + 1729,
    )
    layer_time = time.perf_counter() - t_layer0

    stats.construct_time = time.perf_counter() - t_construct0
    stats.solve_time = st_anchor.solve_time
    stats.total_time = stats.construct_time
    stats.solve_calls = st_anchor.solve_calls
    info = {
        "anchor_size": int(C0.size),
        "anchor_solve_time": float(st_anchor.solve_time),
        "layer_time": float(layer_time),
        "anchor_lam": float(lam_anchor),
        "anchor_norm": float(np.linalg.norm(w_anchor)),
    }
    return idx.astype(int), weights_counts.astype(np.float64), stats, info


def solve_weighted_cvxpy(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    kappa: float,
    rho: float,
    solver_preference: str = "MOSEK",
    w_radius: float | None = None,
    lambda_cap: float | None = None,
    joint_radius: float | None = None,
) -> tuple[np.ndarray, float, float, TimerStats]:
    M, d = X.shape
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / max(float(np.sum(weights)), 1e-12)
    stats = TimerStats()
    t_total0 = time.perf_counter()

    w = cp.Variable(d)
    lam = cp.Variable(nonneg=True)
    s = cp.Variable(M)
    margin = X @ w
    constraints = [
        s >= 1 - cp.multiply(y, margin),
        s >= 1 + cp.multiply(y, margin) - kappa * lam,
        cp.norm(w, 2) <= lam,
        s >= 0,
    ]
    if w_radius is not None:
        constraints.append(cp.norm(w, 2) <= float(w_radius))
    if lambda_cap is not None:
        constraints.append(lam <= float(lambda_cap))
    if joint_radius is not None:
        constraints.append(cp.norm(cp.hstack([w, lam]), 2) <= float(joint_radius))
    obj = cp.Minimize(rho * lam + weights @ s)
    prob = cp.Problem(obj, constraints)

    t_solve0 = time.perf_counter()
    if solver_preference.upper() == "MOSEK":
        try:
            prob.solve(solver=cp.MOSEK, verbose=False)
        except Exception:
            prob.solve(solver=cp.SCS, verbose=False)
    else:
        prob.solve(solver=cp.SCS, verbose=False)
    stats.solve_time = time.perf_counter() - t_solve0
    stats.solve_calls = 1
    stats.total_time = time.perf_counter() - t_total0

    w_val = np.array(w.value).reshape(-1)
    lam_val = float(lam.value) if lam.value is not None else 0.0
    obj_weighted = dro_weighted_objective_value(X, y, weights, w_val, lam_val, kappa, rho)
    return w_val, lam_val, obj_weighted, stats


def solve_weighted_projected_sgd(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    kappa: float,
    rho: float,
    steps: int = 3000,
    batch_size: int = 512,
    eta0: float = 0.25,
    seed: int = 0,
) -> tuple[np.ndarray, float, float, TimerStats]:
    rng = np.random.default_rng(seed)
    M, d = X.shape
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / max(float(np.sum(weights)), 1e-12)

    stats = TimerStats()
    t_total0 = time.perf_counter()
    w = np.zeros(d, dtype=np.float64)
    lam = 0.0
    w, lam = soc_project(w, lam)

    t_solve0 = time.perf_counter()
    for t in range(int(steps)):
        eta = eta0 / np.sqrt(t + 1.0)
        idx = rng.choice(M, size=min(int(batch_size), M), replace=True, p=weights)
        w, lam = projected_minibatch_step(w, lam, X[idx], y[idx], kappa, rho, eta)
    stats.solve_time = time.perf_counter() - t_solve0
    stats.solve_calls = int(steps)
    stats.total_time = time.perf_counter() - t_total0

    obj_weighted = dro_weighted_objective_value(X, y, weights, w, lam, kappa, rho)
    return w, float(lam), obj_weighted, stats


def p2l_vanilla_cvxpy_rebuild_warmstart(
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    tau: float = 1e-2,
    max_add: int = 2000,
    add_batch: int = 25,
    solver_preference: str = "MOSEK",
    stop_quantile: float = 0.995,
) -> tuple[np.ndarray, float, np.ndarray, float, TimerStats]:
    N, d = X.shape
    y = y.astype(np.float64)

    stats = TimerStats()
    t_total0 = time.perf_counter()

    in_T = np.zeros(N, dtype=bool)
    T: list[int] = []


    w_prev = np.zeros(d, dtype=np.float64)
    lam_prev = 0.0
    s_prev = np.zeros(0, dtype=np.float64)

    def solve_on_T(T_idx: np.ndarray, w_init: np.ndarray, lam_init: float, s_init: np.ndarray):
        m = len(T_idx)


        if m == 0:
            return np.zeros(d, dtype=np.float64), 0.0

        Xt = X[T_idx]
        yt = y[T_idx]

        w = cp.Variable(d)
        lam = cp.Variable(nonneg=True)
        s = cp.Variable(m)

        margin = Xt @ w
        constraints = [
            s >= 0,
            s >= 1 - cp.multiply(yt, margin),
            s >= 1 + cp.multiply(yt, margin) - kappa * lam,
            cp.norm(w, 2) <= lam,
        ]
        obj = cp.Minimize(rho * lam + cp.sum(s) / m)
        prob = cp.Problem(obj, constraints)


        w.value = w_init
        lam.value = max(0.0, float(lam_init))
        if s_init is not None and s_init.shape[0] == m:
            s.value = s_init
        else:
            s.value = np.maximum(0.0, np.ones(m, dtype=np.float64))

        t0 = time.perf_counter()
        if solver_preference.upper() == "MOSEK":
            try:
                prob.solve(solver=cp.MOSEK, warm_start=True, verbose=False)
            except Exception:
                prob.solve(solver=cp.SCS, warm_start=True, verbose=False)
        else:
            prob.solve(solver=cp.SCS, warm_start=True, verbose=False)

        stats.solve_time += time.perf_counter() - t0
        stats.solve_calls += 1

        w_val = np.array(w.value).reshape(-1)
        lam_val = float(lam.value) if lam.value is not None else 0.0


        s_val = np.array(s.value).reshape(-1) if s.value is not None else np.zeros(m, dtype=np.float64)
        return w_val, lam_val, s_val


    w_val, lam_val = w_prev.copy(), float(lam_prev)

    while True:
        stats.outer_iters += 1


        t0 = time.perf_counter()
        sl = dro_slack_all_with_robust(X, y, w_val, lam_val, kappa)
        stats.slack_time += time.perf_counter() - t0


        t0 = time.perf_counter()
        sl_rem = sl.copy()
        sl_rem[in_T] = -np.inf
        rem = sl_rem[sl_rem > -np.inf]
        q = float(np.quantile(rem, stop_quantile)) if rem.size else 0.0
        if q <= tau:
            stats.select_time += time.perf_counter() - t0
            break
        if len(T) >= max_add:
            stats.select_time += time.perf_counter() - t0
            break

        rem_idx = np.where(~in_T)[0]
        b = min(add_batch, rem_idx.size, max_add - len(T))
        if b <= 0:
            stats.select_time += time.perf_counter() - t0
            break

        rem_sl = sl_rem[rem_idx]
        top_local = np.argpartition(rem_sl, -b)[-b:]
        batch = rem_idx[top_local]
        batch = batch[np.argsort(sl_rem[batch])[::-1]]
        stats.select_time += time.perf_counter() - t0


        for j in batch:
            in_T[int(j)] = True
            T.append(int(j))


        T_idx = np.array(T, dtype=int)


        if s_prev.shape[0] == len(T_idx):
            s_init = s_prev
        else:
            s_init = np.zeros(len(T_idx), dtype=np.float64)
            if s_prev.shape[0] > 0:
                s_init[: s_prev.shape[0]] = s_prev

            if len(T_idx) > s_prev.shape[0]:
                new_part = T_idx[s_prev.shape[0] :]
                s_init[s_prev.shape[0] :] = sl[new_part]

        w_prev = w_val
        lam_prev = lam_val

        w_val, lam_val, s_prev = solve_on_T(T_idx, w_prev, lam_prev, s_init)

    obj_full = dro_objective_value(X, y, w_val, lam_val, kappa, rho)
    stats.total_time = time.perf_counter() - t_total0
    return w_val, lam_val, np.array(T, dtype=int), obj_full, stats


def polish_T_only(
    X: np.ndarray,
    y: np.ndarray,
    T_idx: np.ndarray,
    w: np.ndarray,
    lam: float,
    kappa: float,
    rho: float,
    steps: int = 3000,
    batch_size: int = 512,
    eta0: float = 0.05,
    seed: int = 0,
):
    if T_idx.size == 0:
        return w, lam

    rng = np.random.default_rng(seed)
    M = T_idx.size
    t = 0
    for _ in range(steps):
        pick = rng.integers(0, M, size=min(batch_size, M))
        idx = T_idx[pick]
        eta = eta0 / np.sqrt(t + 1.0)
        t += 1
        w, lam = projected_minibatch_step(w, lam, X[idx], y[idx], kappa, rho, eta)
    return w, lam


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


def projected_subgrad_step(
    w: np.ndarray,
    lam: float,
    x: np.ndarray,
    y: float,
    kappa: float,
    rho: float,
    eta: float,
) -> tuple[np.ndarray, float]:
    m = float(y * (x @ w))
    a = 1.0 - m
    b = 1.0 + m - kappa * lam
    s = max(0.0, a, b)

    gw = np.zeros_like(w)
    glam = 0.0

    if s <= 0.0:
        glam = rho
    elif (a >= b) and (a >= 0.0):
        gw = -y * x
        glam = rho
    else:
        gw = +y * x
        glam = rho - kappa

    w_new = w - eta * gw
    lam_new = lam - eta * glam
    w_new, lam_new = soc_project(w_new, lam_new)
    if lam_new < 0.0:
        return np.zeros_like(w_new), 0.0
    return w_new, lam_new


def dro_branches_batch(Xb: np.ndarray, yb: np.ndarray, w: np.ndarray, lam: float, kappa: float):
    m = yb * (Xb @ w)
    a = 1.0 - m
    b = 1.0 + m - kappa * lam
    active_a = (a >= b) & (a >= 0.0)
    active_b = (b > a) & (b >= 0.0)
    return active_a, active_b


def dro_minibatch_subgrad(
    Xb: np.ndarray,
    yb: np.ndarray,
    w: np.ndarray,
    lam: float,
    kappa: float,
    rho: float,
):
    active_a, active_b = dro_branches_batch(Xb, yb, w, lam, kappa)

    B = Xb.shape[0]
    gw = np.zeros_like(w)

    if np.any(active_a):
        gw += -(yb[active_a] @ Xb[active_a])
    if np.any(active_b):
        gw += +(yb[active_b] @ Xb[active_b])

    gw /= B
    glam = rho + (-kappa) * (np.sum(active_b) / B)
    return gw, float(glam)


def dro_per_sample_loss_subgradients(
    Xb: np.ndarray,
    yb: np.ndarray,
    w: np.ndarray,
    lam: float,
    kappa: float,
) -> np.ndarray:
    active_a, active_b = dro_branches_batch(Xb, yb, w, lam, kappa)
    gw = np.zeros_like(Xb, dtype=np.float64)
    gw[active_a] = -yb[active_a, None] * Xb[active_a]
    gw[active_b] = yb[active_b, None] * Xb[active_b]
    glam = np.zeros(Xb.shape[0], dtype=np.float64)
    glam[active_b] = -float(kappa)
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


def svm_project_theta(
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
):
    gw, glam = dro_minibatch_subgrad(Xb, yb, w, lam, kappa, rho)
    w_new = w - eta * gw
    lam_new = lam - eta * glam
    w_new, lam_new = domain_project(w_new, lam_new, w_radius, lambda_cap, joint_radius)
    if lam_new < 0.0:
        return np.zeros_like(w_new), 0.0
    return w_new, lam_new


def polish_full_objective(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    lam: float,
    kappa: float,
    rho: float,
    steps: int = 3000,
    batch_size: int = 512,
    eta0: float = 0.05,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    t = 0
    for _ in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        eta = eta0 / np.sqrt(t + 1.0)
        t += 1
        w, lam = projected_minibatch_step(w, lam, X[idx], y[idx], kappa, rho, eta)
    return w, lam

def p2l_projected_trust_region_batch_polished_T_only(
    X: np.ndarray,
    y: np.ndarray,
    kappa: float,
    rho: float,
    tau: float = 1e-2,


    stop_quantile: float = 0.995,
    stop_rule: str = "max",
    add_batch: int = 10,
    max_add: int = 3000,


    K_inner: int = 30,
    eta0: float = 0.25,

    recent_buffer: int = 0,
    seed: int = 0,


    inner_batch_size: int = 512,

    hard_step_prob: float = 0.0,
    obj_check_every: int | None = None,
    obj_rel_tol: float = 1e-3,


    do_polish: bool = True,
    polish_steps: int = 3000,
    polish_batch: int = 512,
    polish_eta0: float = 0.05,


    slack_check_every: int = 1,


    inner_budget_exponent: float = 0.5,
    rho_reduce_inner: bool = True,


    candidate_batch_sizes: tuple[int, ...] = (8, 16, 32, 64, 128),
    bootstrap_outer_iters: int = 8,
    bootstrap_batch: int = 8,
    bootstrap_min_T: int = 512,
    local_target_floor: float = 1e-4,
    pafo_tau_floor: float = 1.0e-12,
    alpha_low_rho: float = 0.10,
    alpha_mid_rho: float = 0.15,
    alpha_high_rho: float = 0.25,
    rho_low_threshold: float = 1e-3,
    rho_mid_threshold: float = 1e-2,
    trust_eta_low: float = 0.25,
    trust_eta_high: float = 0.75,
    trust_shrink: float = 0.5,
    trust_grow: float = 1.5,
    batch_cap_init: int = 16,
    max_batch_absolute: int = 128,
    max_batch_fraction_of_T: float = 0.25,
    monitor_top_q: int = 0,
    debug_print: bool = False,
    pafo_batching: str = "objective_perturbation",
    shock_fraction: float = 0.25,
    shock_fraction_mode: str = "constant",
    shock_fraction_min: float = 0.05,
    shock_fraction_max: float = 1.0,
    shock_residual_scale: float = 0.25,
    adaptive_c_sigma: float = 0.5,
    adaptive_s_min: float = 0.05,
    adaptive_s_max: float = 0.5,
    eta_grow: float = 1.0,
    J_max: int | None = None,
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


    eval_full_objective: bool = True,
):


    if max_add is None:
        max_add = X.shape[0]
    else:
        max_add = int(max_add)
    if add_batch is None:
        add_batch = 10
    else:
        add_batch = int(add_batch)
    if K_inner is None:
        K_inner = 30
    else:
        K_inner = int(K_inner)
    if eta0 is None:
        eta0 = 0.25
    else:
        eta0 = float(eta0)

    recent_buffer = 0
    if inner_batch_size is None:
        inner_batch_size = 512
    else:
        inner_batch_size = int(inner_batch_size)

    hard_step_prob = 0.0
    if polish_steps is None:
        polish_steps = 1000
    else:
        polish_steps = int(polish_steps)
    if polish_batch is None:
        polish_batch = 512
    else:
        polish_batch = int(polish_batch)
    if polish_eta0 is None:
        polish_eta0 = 0.05
    else:
        polish_eta0 = float(polish_eta0)
    if slack_check_every is None:
        slack_check_every = 1
    else:
        slack_check_every = max(1, int(slack_check_every))
    if candidate_batch_sizes is None:
        candidate_batch_sizes = ()
    else:
        candidate_batch_sizes = tuple(candidate_batch_sizes)
    if bootstrap_outer_iters is None:
        bootstrap_outer_iters = 0
    else:
        bootstrap_outer_iters = int(bootstrap_outer_iters)
    if bootstrap_batch is None:
        bootstrap_batch = 8
    else:
        bootstrap_batch = int(bootstrap_batch)
    if bootstrap_min_T is None:
        bootstrap_min_T = 0
    else:
        bootstrap_min_T = int(bootstrap_min_T)
    if batch_cap_init is None:
        batch_cap_init = 16
    else:
        batch_cap_init = int(batch_cap_init)
    if max_batch_absolute is None:
        max_batch_absolute = 128
    else:
        max_batch_absolute = int(max_batch_absolute)
    if max_batch_fraction_of_T is None:
        max_batch_fraction_of_T = 0.25
    else:
        max_batch_fraction_of_T = float(max_batch_fraction_of_T)
    if monitor_top_q is None:
        monitor_top_q = 0
    else:
        monitor_top_q = int(monitor_top_q)

    rng = np.random.default_rng(seed)
    N, d = X.shape

    stats = TimerStats()
    t_total0 = time.perf_counter()


    w = np.zeros(d, dtype=np.float64)
    lam = 0.0
    w, lam = domain_project(w, lam, w_radius, lambda_cap, joint_radius)

    in_T = np.zeros(N, dtype=bool)
    T: list[int] = []

    t_step = 0
    outer_iter = 0
    last_obj = None
    batch_cap = int(max(1, batch_cap_init))
    batching_mode = str(pafo_batching or "").lower()
    use_oracle_safe_prefix = batching_mode == "oracle_residual_budget_safe_prefix"
    use_residual_budget = batching_mode in ("residual_budget", "residual_budget_splitting")
    use_adaptive_stationarity_shock = batching_mode in ("adaptive_stationarity_shock", "adaptive_gradient_shock", "adaptive_shock")
    use_gradient_shock = use_oracle_safe_prefix or use_residual_budget or use_adaptive_stationarity_shock or batching_mode in ("gradient_shock", "stationarity_shock", "gradient_perturbation")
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
        if str(stop_rule).lower() not in ("max", "p2l", "preferent"):
            raise ValueError("oracle_residual_budget_safe_prefix requires stop_rule='max'.")
        if bool(do_polish) or int(polish_steps) != 0:
            raise ValueError("oracle_residual_budget_safe_prefix requires final polish to be disabled.")
        if float(residual_budget_target_fraction) < 0.0:
            raise ValueError("residual_budget.target_residual_fraction must be nonnegative.")
        if J_max is not None and int(J_max) < 0:
            raise ValueError("J_max must be nonnegative.")
        if int(residual_check_every) < 1:
            raise ValueError("residual_check_every must be at least one.")
    shock_values: list[float] = []
    shock_fractions: list[float] = []
    residual_values: list[float] = []
    inner_steps_used: list[int] = []
    gate_failures = 0
    adaptive_trace: list[dict[str, float | int | bool | str]] = []
    termination_reason = "not_finished"
    p2l_stop_satisfied = False
    certified_run = False

    cached_sl: np.ndarray | None = None
    cached_stop_score: float = float("inf")
    cached_outer_iter: int = -1

    def current_eta():
        return eta0 / np.sqrt(t_step + 1.0)

    def compute_slacks_and_stop_score():
        nonlocal cached_sl, cached_stop_score, cached_outer_iter
        t0 = time.perf_counter()
        sl = dro_slack_all_with_robust(X, y, w, lam, kappa)
        stats.slack_time += time.perf_counter() - t0

        rem = sl[~in_T]
        if rem.size == 0:
            score = 0.0
        elif str(stop_rule).lower() in ("max", "p2l", "preferent"):
            score = float(np.max(rem))
        else:
            score = float(np.quantile(rem, stop_quantile))
        cached_sl = sl
        cached_stop_score = score
        cached_outer_iter = outer_iter

    def remaining_sorted_indices_and_slacks(sl: np.ndarray):
        rem_idx = np.where(~in_T)[0]
        if rem_idx.size == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float64)
        rem_sl = sl[rem_idx]


        order = np.lexsort((rem_idx, -rem_sl))
        return rem_idx[order], rem_sl[order]

    def fixed_inner_budget():
        exp = float(inner_budget_exponent)
        if exp < 0.0:
            raise ValueError("inner_budget_exponent must be >= 0.")
        base = max(1, int(add_batch))
        total = int(np.ceil(K_inner * (base ** exp)))
        total = max(1, total)

        if rho_reduce_inner:
            if rho >= 0.03:
                total = max(10, total // 2)
            if rho >= 0.05:
                total = max(10, total // 2)
        return total

    K_fixed = fixed_inner_budget()

    def current_alpha():
        if rho <= rho_low_threshold:
            return float(alpha_low_rho)
        if rho <= rho_mid_threshold:
            return float(alpha_mid_rho)
        return float(alpha_high_rho)

    def current_local_target(mean_T_slack: float, top_remaining_slack: float):


        ref = max(float(mean_T_slack), float(top_remaining_slack), float(pafo_tau_floor))
        return float(current_alpha() * ref)

    def current_feasible_upper(rem_count: int, cap: int):
        feasible_upper = min(rem_count, max_add - len(T), int(max_batch_absolute))
        if feasible_upper <= 0:
            return 0
        local_cap = int(max(1, cap))
        if len(T) > 0 and max_batch_fraction_of_T > 0:
            local_cap = min(local_cap, int(np.ceil(max_batch_fraction_of_T * len(T))))
            local_cap = max(local_cap, 1)
        feasible_upper = min(feasible_upper, max(1, local_cap))
        return int(max(0, feasible_upper))

    def prefix_perturbation_from_cumsum(rem_sl_cumsum: np.ndarray, mean_T: float, m: int, b: int):
        if b <= 0 or rem_sl_cumsum.size == 0:
            return 0.0
        b = min(int(b), int(rem_sl_cumsum.size))
        mean_B = float(rem_sl_cumsum[b - 1] / float(b))
        denom = float(m + b)
        return float((b / denom) * max(0.0, mean_B - float(mean_T))) if denom > 0 else 0.0

    def choose_selected_prefix_batch(sl: np.ndarray, cap: int):
        rem_idx_sorted, rem_sl_sorted = remaining_sorted_indices_and_slacks(sl)
        if rem_idx_sorted.size == 0:
            return np.array([], dtype=int), 0.0, 0.0, None

        feasible_upper = current_feasible_upper(rem_idx_sorted.size, cap)
        if feasible_upper <= 0:
            return np.array([], dtype=int), 0.0, 0.0, None

        m = int(len(T))
        mean_T = float(np.mean(sl[np.array(T, dtype=int)])) if m > 0 else 0.0
        prefix_sl = rem_sl_sorted[:feasible_upper]
        prefix_cumsum = np.cumsum(prefix_sl)
        top_remaining = float(prefix_sl[0]) if prefix_sl.size else 0.0
        target_delta = current_local_target(mean_T, top_remaining)


        chosen_b = int(feasible_upper)
        chosen_delta = prefix_perturbation_from_cumsum(prefix_cumsum, mean_T, m, chosen_b)
        for b in range(1, int(feasible_upper) + 1):
            delta_b = prefix_perturbation_from_cumsum(prefix_cumsum, mean_T, m, b)
            if delta_b >= target_delta:
                chosen_b = int(b)
                chosen_delta = float(delta_b)
                break

        batch = rem_idx_sorted[:chosen_b].astype(int)
        assert np.array_equal(batch, rem_idx_sorted[:batch.size])
        return batch, mean_T, target_delta, chosen_delta

    def objective_on_indices(idx: np.ndarray, w_eval: np.ndarray, lam_eval: float):
        if idx.size == 0:
            return float(rho * lam_eval)
        return dro_objective_value(X[idx], y[idx], w_eval, lam_eval, kappa, rho)

    def objective_for_stopping():
        if eval_full_objective:
            return dro_objective_value(X, y, w, lam, kappa, rho)
        if len(T) == 0:
            return rho * lam + 0.0
        T_idx = np.array(T, dtype=int)
        return objective_on_indices(T_idx, w, lam)

    R_x = float(np.max(np.linalg.norm(X, axis=1))) if X.size else 1.0
    G_l = float(np.sqrt(R_x * R_x + float(kappa) ** 2))

    def oracle_quantities(T_idx: np.ndarray):
        loss_grads = dro_per_sample_loss_subgradients(X[T_idx], y[T_idx], w, lam, kappa)
        g_T_loss = np.mean(loss_grads, axis=0)
        g_r = np.zeros(d + 1, dtype=np.float64)
        g_r[-1] = float(rho)
        s_T = g_r + g_T_loss
        theta = np.concatenate([w, np.array([lam], dtype=np.float64)])
        p = soc_oracle_residual(theta, s_T)
        H = selected_history_shock_bound(G_l, g_T_loss)
        return loss_grads, g_T_loss, p, H

    def bundle_mean_loss_components(theta_eval: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
        theta_eval = svm_project_theta(theta_eval, d, w_radius, lambda_cap, joint_radius)
        w_eval = theta_eval[:d]
        lam_eval = float(theta_eval[d])
        losses = dro_slack_all_with_robust(X[idx], y[idx], w_eval, lam_eval, kappa)
        loss_grads = dro_per_sample_loss_subgradients(X[idx], y[idx], w_eval, lam_eval, kappa)
        return float(np.mean(losses)), np.mean(loss_grads, axis=0)

    def bundle_selected_objective(theta_eval: np.ndarray, idx: np.ndarray) -> SelectedObjectiveEvaluation:
        theta_eval = svm_project_theta(theta_eval, d, w_radius, lambda_cap, joint_radius)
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
        theta_eval = svm_project_theta(theta_eval, d, w_radius, lambda_cap, joint_radius)
        loss_grads = dro_per_sample_loss_subgradients(X[idx], y[idx], theta_eval[:d], float(theta_eval[d]), kappa)
        g_T_loss = np.mean(loss_grads, axis=0)
        g_r = np.zeros(d + 1, dtype=np.float64)
        g_r[-1] = float(rho)
        return float(soc_oracle_residual(theta_eval, g_r + g_T_loss))

    bundle_task = CallbackBundleTask(
        dimension=d + 1,
        evaluate_selected_objective_fn=bundle_selected_objective,
        evaluate_mean_loss_components_fn=bundle_mean_loss_components,
        project_fn=lambda z: svm_project_theta(z, d, w_radius, lambda_cap, joint_radius),
        oracle_residual_fn=bundle_oracle_residual,
    )

    def correction_target(active_size: int) -> float:
        base = float(oracle_safe_correction_residual_fraction) * G_l
        if str(oracle_safe_residual_schedule).lower() == "inverse_sqrt_active":
            return float(base / np.sqrt(max(1, int(active_size))))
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

    def scheduled_shock_fraction(residual: float | None = None) -> float:
        if use_adaptive_stationarity_shock and residual is not None and np.isfinite(residual):
            return adaptive_shock_fraction(residual, G_l, adaptive_c_sigma, adaptive_s_min, adaptive_s_max)
        mode = str(shock_fraction_mode or "constant").lower()
        if mode in ("adaptive", "residual", "residual_adaptive") and residual is not None and np.isfinite(residual):
            raw = float(shock_residual_scale) * float(residual) / max(G_l, 1e-12)
            return float(np.clip(raw, float(shock_fraction_min), float(shock_fraction_max)))
        return float(np.clip(float(shock_fraction), 1e-12, 1.999999))

    if use_oracle_safe_prefix:
        if str(oracle_safe_initial_selection_strategy).lower() != "fixed_prefix":
            raise ValueError("oracle_residual_budget_safe_prefix currently requires fixed_prefix initialization.")
        init_size = min(max(1, int(oracle_safe_initial_selected_size)), N, max_add)
        init = np.arange(init_size, dtype=int)
        in_T[init] = True
        T.extend(init.tolist())
        stats.batch_sizes.append(int(init_size))

    while True:
        stats.outer_iters += 1
        if len(T) >= max_add:
            termination_reason = "max_add_reached_with_violators" if use_oracle_safe_prefix else "max_add_reached"
            break

        current_shock_fraction = scheduled_shock_fraction()
        if use_gradient_shock and len(T) > 0:
            T_gate = np.array(T, dtype=int)
            if use_oracle_safe_prefix:
                loss_grads_T, g_T_loss, residual, H_k = oracle_quantities(T_gate)
                correction_epsilon = correction_target(T_gate.size)
                target_residual_band = float("nan")
                sigma_k = float("nan")
                one_point_required = float("nan")
                residual_pre = float(residual)
                gate_threshold = correction_epsilon
                current_shock_fraction = float("nan")
            else:
                gw_full, glam_full = dro_minibatch_subgrad(X[T_gate], y[T_gate], w, lam, kappa, rho)
                theta = np.concatenate([w, np.array([lam], dtype=np.float64)])
                grad = np.concatenate([gw_full, np.array([glam_full], dtype=np.float64)])
                residual = projected_gradient_residual(theta, grad, current_eta(), lambda z: svm_project_theta(z, d, w_radius, lambda_cap, joint_radius))
                residual_pre = float(residual)
                current_shock_fraction = scheduled_shock_fraction(residual)
                sigma_k = current_shock_fraction * G_l
                target_residual_band = float(residual_budget_target_fraction) * G_l if use_residual_budget else float("nan")
                min_shock_budget = float(residual_budget_min_shock_fraction) * G_l if use_residual_budget else 0.0
                gate_threshold = max(0.0, target_residual_band - min_shock_budget) if use_residual_budget else float(eta_grow) * sigma_k
            residual_pre = float(residual)
            max_steps = int(bundle_config.max_bundle_iterations) if (use_proximal_bundle and use_oracle_safe_prefix) else int(K_fixed if J_max is None else J_max)
            steps_done = 0
            if use_proximal_bundle and use_oracle_safe_prefix:
                theta0 = np.concatenate([w, np.array([lam], dtype=np.float64)])
                correction = solve_selected_with_proximal_bundle(
                    bundle_task,
                    T_gate,
                    theta0,
                    bundle_state,
                    correction_epsilon,
                    bundle_config,
                    outer_iter=outer_iter,
                )
                bundle_state = correction.bundle_state
                theta_new = svm_project_theta(correction.theta, d, w_radius, lambda_cap, joint_radius)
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
                t0 = time.perf_counter()
                while steps_done <= max_steps:
                    if use_oracle_safe_prefix:
                        loss_grads_T, g_T_loss, residual, H_k = oracle_quantities(T_gate)
                        correction_epsilon = correction_target(T_gate.size)
                        gate_threshold = correction_epsilon
                    else:
                        gw_full, glam_full = dro_minibatch_subgrad(X[T_gate], y[T_gate], w, lam, kappa, rho)
                        theta = np.concatenate([w, np.array([lam], dtype=np.float64)])
                        grad = np.concatenate([gw_full, np.array([glam_full], dtype=np.float64)])
                        residual = projected_gradient_residual(theta, grad, current_eta(), lambda z: svm_project_theta(z, d, w_radius, lambda_cap, joint_radius))
                    if not use_oracle_safe_prefix and not use_adaptive_stationarity_shock and not use_residual_budget:
                        current_shock_fraction = scheduled_shock_fraction(residual)
                        sigma_k = current_shock_fraction * G_l
                        gate_threshold = float(eta_grow) * sigma_k
                    if (residual <= correction_epsilon if use_oracle_safe_prefix else residual <= gate_threshold):
                        break
                    if steps_done >= max_steps:
                        break
                    take = min(check_every, max_steps - steps_done)
                    for _ in range(take):
                        eta = current_eta()
                        t_step += 1
                        M = T_gate.size
                        pick = rng.integers(0, M, size=min(inner_batch_size, M))
                        idx = T_gate[pick]
                        w, lam = projected_minibatch_step(w, lam, X[idx], y[idx], kappa, rho, eta, w_radius, lambda_cap, joint_radius)
                    steps_done += int(take)
                stats.solve_time += time.perf_counter() - t0
                stats.solve_calls += 1
            if use_oracle_safe_prefix:
                loss_grads_T, g_T_loss, residual, H_k = oracle_quantities(T_gate)
                correction_epsilon = correction_target(T_gate.size)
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
            cached_sl = None

        if (cached_sl is None) or (outer_iter % slack_check_every == 0):
            compute_slacks_and_stop_score()

        if cached_stop_score <= tau:
            if cached_outer_iter != outer_iter:
                compute_slacks_and_stop_score()
            if cached_stop_score <= tau:
                termination_reason = "p2l_stop_satisfied"
                p2l_stop_satisfied = True
                certified_run = bool(use_oracle_safe_prefix)
                break

        in_bootstrap = (len(T) == 0) if use_oracle_safe_prefix else ((outer_iter < bootstrap_outer_iters) or (len(T) < bootstrap_min_T))
        if in_bootstrap:


            rem_idx_sorted, rem_sl_sorted = remaining_sorted_indices_and_slacks(cached_sl)
            if use_oracle_safe_prefix:
                keep = rem_sl_sorted > float(tau)
                rem_idx_sorted = rem_idx_sorted[keep]
                rem_sl_sorted = rem_sl_sorted[keep]
            if rem_idx_sorted.size == 0:
                break
            chosen_b = min(int(bootstrap_batch), rem_idx_sorted.size, max_add - len(T))
            if not use_oracle_safe_prefix:
                chosen_b = min(chosen_b, int(max_batch_absolute))
            if not use_oracle_safe_prefix and len(T) > 0 and max_batch_fraction_of_T > 0:
                chosen_b = min(chosen_b, max(1, int(np.ceil(max_batch_fraction_of_T * len(T)))))
                chosen_b = max(1, chosen_b)
            batch = rem_idx_sorted[:chosen_b].astype(int)
            assert np.array_equal(batch, rem_idx_sorted[:batch.size])
            mean_T_slack = float(np.mean(cached_sl[np.array(T, dtype=int)])) if len(T) > 0 else 0.0
            top_remaining = float(rem_sl_sorted[0]) if rem_sl_sorted.size else 0.0
            target_delta = current_local_target(mean_T_slack, top_remaining)
            prefix_cumsum = np.cumsum(rem_sl_sorted[:chosen_b])
            chosen_delta = prefix_perturbation_from_cumsum(prefix_cumsum, mean_T_slack, len(T), chosen_b)
        else:
            if use_gradient_shock:
                rem_idx_sorted, rem_sl_sorted = remaining_sorted_indices_and_slacks(cached_sl)
                if use_oracle_safe_prefix:
                    keep = rem_sl_sorted > float(tau)
                    rem_idx_sorted = rem_idx_sorted[keep]
                    rem_sl_sorted = rem_sl_sorted[keep]
                    target_residual_band, target_growth_batch = residual_band_after_correction(
                        correction_epsilon,
                        H_k,
                        len(T),
                        int(rem_idx_sorted.size),
                    )
                    sigma_k = float(target_residual_band) - float(residual)
                    one_point_required = H_k / float(len(T) + 1)
                    cap_theory = certified_safe_prefix_cap(
                        len(T),
                        int(rem_idx_sorted.size),
                        sigma_k,
                        H_k,
                        eps=float(residual_budget_shock_clip_eps),
                    )
                    chosen_b = min(int(cap_theory), int(max_add - len(T)))
                    if residual_budget_max_batch_absolute is not None:
                        chosen_b = min(chosen_b, int(residual_budget_max_batch_absolute))
                    if chosen_b <= 0:
                        batch = np.array([], dtype=int)
                        mean_T_slack = 0.0
                        target_delta = 0.0
                        chosen_delta = 0.0
                        termination_reason = "invalid_configuration"
                        break
                elif use_residual_budget:
                    if not gate_satisfied and not bool(residual_budget_allow_uncertified_growth):
                        cap_theory = 0
                        chosen_b = 0
                    else:
                        cap_theory = residual_budget_batch_cap(
                            len(T),
                            G_l,
                            sigma_k,
                            int(rem_idx_sorted.size),
                            residual_budget_shock_clip_eps,
                        )
                        cap_absolute = residual_budget_max_batch_absolute if residual_budget_max_batch_absolute is not None else max_batch_absolute
                        cap_fraction = residual_budget_max_batch_fraction_remaining if residual_budget_max_batch_fraction_remaining is not None else max_batch_fraction_of_T
                        chosen_b = apply_engineering_batch_caps(
                            cap_theory,
                            len(T),
                            int(rem_idx_sorted.size),
                            int(max_add - len(T)),
                            cap_absolute,
                            cap_fraction,
                        )
                        if chosen_b <= 0 and bool(residual_budget_allow_uncertified_growth) and rem_idx_sorted.size > 0:
                            chosen_b = min(int(residual_budget_min_batch_if_certified), int(rem_idx_sorted.size), int(max_add - len(T)))
                else:
                    cap_theory = shock_batch_cap(
                        len(T),
                        int(rem_idx_sorted.size),
                        current_shock_fraction,
                        None if use_adaptive_stationarity_shock else int(max_batch_absolute),
                        None if use_adaptive_stationarity_shock else float(max_batch_fraction_of_T),
                    )
                    chosen_b = min(int(cap_theory), int(max_add - len(T)))
                if chosen_b <= 0:
                    batch = np.array([], dtype=int)
                    mean_T_slack = 0.0
                    target_delta = 0.0
                    chosen_delta = 0.0
                else:
                    batch = rem_idx_sorted[:chosen_b].astype(int)
                    assert np.array_equal(batch, rem_idx_sorted[:batch.size])
                    mean_T_slack = float(np.mean(cached_sl[np.array(T, dtype=int)])) if len(T) > 0 else 0.0
                    prefix_cumsum = np.cumsum(rem_sl_sorted[:chosen_b])
                    chosen_delta = prefix_perturbation_from_cumsum(prefix_cumsum, mean_T_slack, len(T), chosen_b)
                    target_delta = current_shock_fraction * G_l
                    shock_fractions.append(float(current_shock_fraction))
                    worst_shock_hat = selected_history_worst_case_shock(len(T), chosen_b, H_k) if use_oracle_safe_prefix else worst_case_stationarity_shock(len(T), chosen_b, G_l)
                    shock_hat = stationarity_shock(
                        dro_per_sample_loss_subgradients(X[np.array(T, dtype=int)], y[np.array(T, dtype=int)], w, lam, kappa),
                        dro_per_sample_loss_subgradients(X[batch], y[batch], w, lam, kappa),
                    )
                    shock_values.append(shock_hat)
                    if use_oracle_safe_prefix:
                        T_union = np.concatenate([np.array(T, dtype=int), batch.astype(int)])
                        _, _, next_residual, _ = oracle_quantities(T_union)
            else:
                batch, mean_T_slack, target_delta, chosen_delta = choose_selected_prefix_batch(cached_sl, batch_cap)

        if batch.size == 0:
            if use_oracle_safe_prefix:
                termination_reason = "optimization_failure_no_certified_growth"
                certified_run = False
            break


        for i_star in batch:
            in_T[int(i_star)] = True
            T.append(int(i_star))

        new_points = np.array(batch, dtype=int)
        buf = np.array(T[-recent_buffer:], dtype=int) if recent_buffer > 0 else new_points
        T_idx_new = np.array(T, dtype=int)
        if (use_adaptive_stationarity_shock or use_residual_budget or use_oracle_safe_prefix) and not in_bootstrap:
            adaptive_trace.append({
                "outer_iter": int(stats.outer_iters),
                "active_size_before": int(T_idx_new.size - new_points.size),
                "active_size_after": int(T_idx_new.size),
                "batch_size": int(new_points.size),
                "G_loss": float(G_l),
                "selected_loss_grad_norm": float(np.linalg.norm(g_T_loss)) if use_oracle_safe_prefix else float("nan"),
                "H_k": float(H_k) if use_oracle_safe_prefix else float("nan"),
                "violating_remaining_count": int(rem_idx_sorted.size) if use_oracle_safe_prefix else -1,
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
                "safe_cap_after_resource_limits": int(chosen_b) if use_oracle_safe_prefix else -1,
                "batch_cap_theory": int(cap_theory),
                "batch_cap_engineering": int(chosen_b),
                "batch_size_actual": int(new_points.size),
                "B_cap": int(chosen_b),
                "inner_steps": int(steps_done),
                "J_max_hit": bool(steps_done >= max_steps),
                "gate_satisfied": bool(gate_satisfied),
                "gate_failure": bool(not gate_satisfied),
                "delta_value": float(chosen_delta),
                "objective_perturbation": float(chosen_delta),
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
                "max_score_before_growth": float(cached_stop_score),
                "tau_stop": float(tau),
                "growth_certified": bool(gate_satisfied and worst_shock_hat <= sigma_k + 1e-12),
                "termination_reason": "",
                "p2l_stop_satisfied": False,
                "certified_run": bool(use_oracle_safe_prefix),
                "status": "grew",
            })


        selected_obj_before = objective_on_indices(T_idx_new, w, lam)


        if not use_gradient_shock:
            t0 = time.perf_counter()
            for _ in range(K_fixed):
                eta = current_eta()
                t_step += 1

                if rng.random() < hard_step_prob:
                    if rng.random() < 0.7:
                        j = int(rng.choice(new_points))
                    else:
                        j = int(rng.choice(buf))
                    w, lam = projected_subgrad_step(w, lam, X[j], y[j], kappa, rho, eta)
                else:
                    M = T_idx_new.size
                    pick = rng.integers(0, M, size=min(inner_batch_size, M))
                    idx = T_idx_new[pick]
                    w, lam = projected_minibatch_step(w, lam, X[idx], y[idx], kappa, rho, eta, w_radius, lambda_cap, joint_radius)

            stats.solve_time += time.perf_counter() - t0


        selected_obj_after = objective_on_indices(T_idx_new, w, lam)
        actual_progress = max(0.0, float(selected_obj_before - selected_obj_after))
        ratio = float(actual_progress / max(chosen_delta if chosen_delta is not None else 0.0, 1e-12))
        stats.batch_sizes.append(int(len(new_points)))
        stats.trust_ratios.append(float(ratio))

        if not in_bootstrap and not use_gradient_shock:
            if ratio < trust_eta_low:
                batch_cap = int(max(bootstrap_batch, np.floor(batch_cap * trust_shrink)))
            elif ratio > trust_eta_high:
                batch_cap = int(np.ceil(batch_cap * trust_grow))


            dynamic_cap_upper = int(max_batch_absolute)
            if len(T) > 0 and max_batch_fraction_of_T > 0:
                dynamic_cap_upper = min(dynamic_cap_upper, max(1, int(np.ceil(max_batch_fraction_of_T * len(T)))))
            batch_cap = int(min(max(bootstrap_batch, batch_cap), max(bootstrap_batch, dynamic_cap_upper)))

        if debug_print:
            print(
                f"[Preferent-PAFO-SVM] outer={outer_iter+1:3d}  |T|={len(T):5d}  "
                f"b={len(new_points):3d}  cap={batch_cap:3d}  bootstrap={int(in_bootstrap)}  "
                f"target={target_delta:.3e}  pred={0.0 if chosen_delta is None else chosen_delta:.3e}  "
                f"sel_prog={actual_progress:.3e}  ratio={ratio:.3e}  Kfixed={K_fixed}"
            )

        outer_iter += 1
        cached_sl = None

        if obj_check_every is not None and (outer_iter % obj_check_every == 0):
            obj_now = objective_for_stopping()
            if last_obj is not None:
                rel_impr = abs(last_obj - obj_now) / (abs(last_obj) + 1e-12)
                if rel_impr <= obj_rel_tol:
                    break
            last_obj = obj_now

    if do_polish and polish_steps > 0 and len(T) > 0:
        t0 = time.perf_counter()
        T_idx = np.array(T, dtype=int)
        w, lam = polish_T_only(
            X, y, T_idx, w, lam, kappa, rho,
            steps=polish_steps,
            batch_size=polish_batch,
            eta0=polish_eta0,
            seed=seed,
        )
        stats.solve_time += time.perf_counter() - t0

    if eval_full_objective:
        obj_full = dro_objective_value(X, y, w, lam, kappa, rho)
    else:
        T_idx = np.array(T, dtype=int)
        obj_full = objective_on_indices(T_idx, w, lam) if T_idx.size else float(rho * lam)

    stats.batch_sizes = [int(x) for x in getattr(stats, "batch_sizes", [])]
    stats.avg_stationarity_shock = float(np.mean(shock_values)) if shock_values else float("nan")
    stats.max_stationarity_shock = float(np.max(shock_values)) if shock_values else float("nan")
    stats.avg_shock_fraction = float(np.mean(shock_fractions)) if shock_fractions else float("nan")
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
    stats.total_time = time.perf_counter() - t_total0
    return w, float(lam), np.array(T, dtype=int), float(obj_full), stats


def main():


    (X_train_full, y_train_full), (X_test_full, y_test_full) = mnist.load_data()

    train_mask = (y_train_full == 1) | (y_train_full == 7)
    test_mask = (y_test_full == 1) | (y_test_full == 7)

    X_train = X_train_full[train_mask].reshape(-1, 28 * 28).astype(np.float64)
    y_train_digits = y_train_full[train_mask].astype(int)

    X_test = X_test_full[test_mask].reshape(-1, 28 * 28).astype(np.float64)
    y_test_digits = y_test_full[test_mask].astype(int)

    y_train = np.where(y_train_digits == 1, 1.0, -1.0).astype(np.float64)
    y_test = np.where(y_test_digits == 1, 1.0, -1.0).astype(np.float64)


    X_train = X_train / 255.0
    X_test = X_test / 255.0

    X_mean = X_train.mean(axis=0)
    X_std = X_train.std(axis=0, ddof=0)
    X_std[X_std == 0] = 1.0
    X_train = (X_train - X_mean) / X_std
    X_test = (X_test - X_mean) / X_std

    N_train, d = X_train.shape
    N_test = X_test.shape[0]


    corruption_mode = "gaussian_boundary_label_flip"


    gaussian_noise_std = 1.0
    random_label_flip_fraction = 0.10
    boundary_label_flip_fraction = 0.10
    corruption_seed = 123

    X_train_clean = X_train.copy()
    y_train_clean = y_train.copy()

    if corruption_mode == "clean":
        corruption_info = {
            "gaussian_noise_std": 0.0,
            "random_label_flip_fraction": 0.0,
            "num_random_label_flips": 0,
            "boundary_label_flip_fraction": 0.0,
            "num_boundary_label_flips": 0,
            "num_label_flips": 0,
            "boundary_reference_train_acc": float("nan"),
            "seed": int(corruption_seed),
        }
    elif corruption_mode in {
        "gaussian",
        "random_label_flip",
        "gaussian_label_flip",
        "boundary_label_flip",
        "gaussian_boundary_label_flip",
    }:
        use_gaussian = corruption_mode in {"gaussian", "gaussian_label_flip", "gaussian_boundary_label_flip"}
        use_random = corruption_mode in {"random_label_flip", "gaussian_label_flip"}
        use_boundary = corruption_mode in {"boundary_label_flip", "gaussian_boundary_label_flip"}
        X_train, y_train, corruption_info = apply_training_corruption(
            X_train,
            y_train,
            gaussian_noise_std=gaussian_noise_std if use_gaussian else 0.0,
            random_label_flip_fraction=random_label_flip_fraction if use_random else 0.0,
            boundary_label_flip_fraction=boundary_label_flip_fraction if use_boundary else 0.0,
            seed=corruption_seed,
        )
    else:
        raise ValueError(
            "corruption_mode must be one of: clean, gaussian, random_label_flip, "
            "gaussian_label_flip, boundary_label_flip, gaussian_boundary_label_flip."
        )


    kappa = 0.5
    rho_values = np.logspace(-4, -1, 10)


    tau = 1e-2


    p2l_max_add = N_train
    p2l_add_batch = 512


    proj_max_add = N_train
    proj_K_inner = 30
    proj_eta0 = 0.25
    proj_recent_buffer = 10

    solver_pref = "MOSEK"


    coreset_ratio = 0.15
    coreset_seed = 0
    run_solver_free_coreset_projected = True
    coreset_projected_steps = 3000
    coreset_projected_batch = 512
    coreset_projected_eta0 = 0.25

    print("\n===== Setup =====")
    print(f"Train size={N_train}, Test size={N_test}, d={d}")
    print(f"Corruption mode={corruption_mode}")
    print(
        f"Training corruption: Gaussian noise std={corruption_info['gaussian_noise_std']}, "
        f"random_flip_fraction={corruption_info['random_label_flip_fraction']}, "
        f"boundary_flip_fraction={corruption_info['boundary_label_flip_fraction']}, "
        f"random_flips={corruption_info['num_random_label_flips']}, "
        f"boundary_flips={corruption_info['num_boundary_label_flips']}, "
        f"total_flips={corruption_info['num_label_flips']}, seed={corruption_info['seed']}"
    )
    if corruption_info['num_boundary_label_flips'] > 0:
        print(f"Boundary reference clean-train accuracy={corruption_info['boundary_reference_train_acc']:.4f}")
    print("Test set: clean/original MNIST 1-vs-7 split, standardized with clean training statistics")
    print(f"kappa={kappa}")
    print(f"rho grid={rho_values}")
    print(f"tau={tau}")
    print(f"Vanilla P2L(CVXPy): max_add={p2l_max_add}, add_batch={p2l_add_batch}, solver={solver_pref}")
    print(f"Projected trust-region batch: max_add={proj_max_add}, K_inner={proj_K_inner}, eta0={proj_eta0}, recent_buffer={proj_recent_buffer}")
    print(f"Coreset baselines: ratio={coreset_ratio:.3f}, solver={solver_pref}")
    if run_solver_free_coreset_projected:
        print(f"Solver-free coreset baselines: projected steps={coreset_projected_steps}, batch={coreset_projected_batch}, eta0={coreset_projected_eta0}")
    print("")


    methods = [
        "Full-CVXPy",
        "UNISAMP+CVXPy",
        "DUALCORE-paper+CVXPy",
        "UNISAMP+Projected",
        "DUALCORE-paper+Projected",
        "P2L+CVXPy",
        "Projected",
    ]
    if not run_solver_free_coreset_projected:
        methods = [m for m in methods if not m.endswith("+Projected") or m == "Projected"]

    obj_vals = {m: [] for m in methods}
    union_vals = {m: [] for m in methods}
    acc_vals = {m: [] for m in methods}
    comp_vals = {m: [] for m in methods}
    time_vals = {m: [] for m in methods}


    for rho in rho_values:
        rho = float(rho)

        print(f"\n================ rho = {rho:.6g} ================")


        w1, lam1, obj1, st1 = solve_full_cvxpy(
            X_train, y_train, kappa=kappa, rho=rho, solver_preference=solver_pref
        )
        u1 = union_metric(X_train, y_train, w1)
        a1 = float(np.mean(predict_linear(X_test, w1) == y_test))
        c1 = 1.0
        t1 = st1.total_time

        obj_vals["Full-CVXPy"].append(obj1)
        union_vals["Full-CVXPy"].append(u1)
        acc_vals["Full-CVXPy"].append(a1)
        comp_vals["Full-CVXPy"].append(c1)
        time_vals["Full-CVXPy"].append(t1)

        print(f"[Full-CVXPy]  obj={obj1:.6e}  lam={lam1:.3e}  ||w||={np.linalg.norm(w1):.3e}  "
              f"acc={a1:.4f}  union={u1:.4f}  time={t1:.3f}s (solve={st1.solve_time:.3f}s)")


        C_uni, W_uni, st_c_uni = make_uniform_coreset(N_train, coreset_ratio, seed=coreset_seed)
        wcu, lamcu, _objcu_weighted, st_cu_solve = solve_weighted_cvxpy(
            X_train[C_uni], y_train[C_uni], W_uni,
            kappa=kappa, rho=rho, solver_preference=solver_pref,
        )
        st_cu_solve.construct_time = st_c_uni.construct_time
        st_cu_solve.total_time += st_c_uni.construct_time
        objcu = dro_objective_value(X_train, y_train, wcu, lamcu, kappa, rho)
        ucu = union_metric(X_train, y_train, wcu)
        acu = float(np.mean(predict_linear(X_test, wcu) == y_test))
        ccu = len(C_uni) / N_train
        tcu = st_cu_solve.total_time
        obj_vals["UNISAMP+CVXPy"].append(objcu)
        union_vals["UNISAMP+CVXPy"].append(ucu)
        acc_vals["UNISAMP+CVXPy"].append(acu)
        comp_vals["UNISAMP+CVXPy"].append(ccu)
        time_vals["UNISAMP+CVXPy"].append(tcu)
        print(f"[UNISAMP+CVXPy]  obj={objcu:.6e}  |C|={len(C_uni):4d} ({ccu:.3f})  "
              f"lam={lamcu:.3e}  ||w||={np.linalg.norm(wcu):.3e}  acc={acu:.4f}  union={ucu:.4f}  "
              f"time={tcu:.3f}s (construct={st_cu_solve.construct_time:.3f}s, solve={st_cu_solve.solve_time:.3f}s)")

        C_dual, W_dual, st_c_dual, info_dual = make_paper_dualcore_svm_coreset(
            X_train, y_train, kappa=kappa, rho=rho, coreset_ratio=coreset_ratio,
            solver_preference=solver_pref, seed=coreset_seed,
        )
        wcd, lamcd, _objcd_weighted, st_cd_solve = solve_weighted_cvxpy(
            X_train[C_dual], y_train[C_dual], W_dual,
            kappa=kappa, rho=rho, solver_preference=solver_pref,
        )
        st_cd_solve.construct_time = st_c_dual.construct_time
        st_cd_solve.total_time += st_c_dual.construct_time
        objcd = dro_objective_value(X_train, y_train, wcd, lamcd, kappa, rho)
        ucd = union_metric(X_train, y_train, wcd)
        acd = float(np.mean(predict_linear(X_test, wcd) == y_test))
        ccd = len(C_dual) / N_train
        tcd = st_cd_solve.total_time
        obj_vals["DUALCORE-paper+CVXPy"].append(objcd)
        union_vals["DUALCORE-paper+CVXPy"].append(ucd)
        acc_vals["DUALCORE-paper+CVXPy"].append(acd)
        comp_vals["DUALCORE-paper+CVXPy"].append(ccd)
        time_vals["DUALCORE-paper+CVXPy"].append(tcd)
        print(f"[DUALCORE-paper+CVXPy]  obj={objcd:.6e}  |C|={len(C_dual):4d} ({ccd:.3f})  "
              f"lam={lamcd:.3e}  ||w||={np.linalg.norm(wcd):.3e}  acc={acd:.4f}  union={ucd:.4f}  "
              f"time={tcd:.3f}s (construct={st_cd_solve.construct_time:.3f}s, anchor={info_dual['anchor_solve_time']:.3f}s, layer={info_dual['layer_time']:.3f}s, solve={st_cd_solve.solve_time:.3f}s)")

        if run_solver_free_coreset_projected:
            wpu, lampu, _objpu_weighted, st_pu = solve_weighted_projected_sgd(
                X_train[C_uni], y_train[C_uni], W_uni,
                kappa=kappa, rho=rho,
                steps=coreset_projected_steps,
                batch_size=coreset_projected_batch,
                eta0=coreset_projected_eta0,
                seed=coreset_seed,
            )
            st_pu.construct_time = st_c_uni.construct_time
            st_pu.total_time += st_c_uni.construct_time
            objpu = dro_objective_value(X_train, y_train, wpu, lampu, kappa, rho)
            upu = union_metric(X_train, y_train, wpu)
            apu = float(np.mean(predict_linear(X_test, wpu) == y_test))
            tpu = st_pu.total_time
            obj_vals["UNISAMP+Projected"].append(objpu)
            union_vals["UNISAMP+Projected"].append(upu)
            acc_vals["UNISAMP+Projected"].append(apu)
            comp_vals["UNISAMP+Projected"].append(ccu)
            time_vals["UNISAMP+Projected"].append(tpu)
            print(f"[UNISAMP+Projected]  obj={objpu:.6e}  |C|={len(C_uni):4d} ({ccu:.3f})  "
                  f"lam={lampu:.3e}  ||w||={np.linalg.norm(wpu):.3e}  acc={apu:.4f}  union={upu:.4f}  "
                  f"time={tpu:.3f}s (construct={st_pu.construct_time:.3f}s, solve={st_pu.solve_time:.3f}s, steps={coreset_projected_steps})")

            wpd, lampd, _objpd_weighted, st_pd = solve_weighted_projected_sgd(
                X_train[C_dual], y_train[C_dual], W_dual,
                kappa=kappa, rho=rho,
                steps=coreset_projected_steps,
                batch_size=coreset_projected_batch,
                eta0=coreset_projected_eta0,
                seed=coreset_seed,
            )
            st_pd.construct_time = st_c_dual.construct_time
            st_pd.total_time += st_c_dual.construct_time
            objpd = dro_objective_value(X_train, y_train, wpd, lampd, kappa, rho)
            upd = union_metric(X_train, y_train, wpd)
            apd = float(np.mean(predict_linear(X_test, wpd) == y_test))
            tpd = st_pd.total_time
            obj_vals["DUALCORE-paper+Projected"].append(objpd)
            union_vals["DUALCORE-paper+Projected"].append(upd)
            acc_vals["DUALCORE-paper+Projected"].append(apd)
            comp_vals["DUALCORE-paper+Projected"].append(ccd)
            time_vals["DUALCORE-paper+Projected"].append(tpd)
            print(f"[DUALCORE-paper+Projected]  obj={objpd:.6e}  |C|={len(C_dual):4d} ({ccd:.3f})  "
                  f"lam={lampd:.3e}  ||w||={np.linalg.norm(wpd):.3e}  acc={apd:.4f}  union={upd:.4f}  "
                  f"time={tpd:.3f}s (construct={st_pd.construct_time:.3f}s, anchor={info_dual['anchor_solve_time']:.3f}s, layer={info_dual['layer_time']:.3f}s, solve={st_pd.solve_time:.3f}s, steps={coreset_projected_steps})")


        w2, lam2, T2, obj2, st2 = p2l_vanilla_cvxpy_rebuild_warmstart(
            X_train, y_train,
            kappa=kappa,
            rho=rho,
            tau=tau,
            max_add=p2l_max_add,
            add_batch=p2l_add_batch,
            solver_preference=solver_pref,
        )

        u2 = union_metric(X_train, y_train, w2)
        a2 = float(np.mean(predict_linear(X_test, w2) == y_test))
        c2 = len(T2) / N_train
        t2 = st2.total_time

        obj_vals["P2L+CVXPy"].append(obj2)
        union_vals["P2L+CVXPy"].append(u2)
        acc_vals["P2L+CVXPy"].append(a2)
        comp_vals["P2L+CVXPy"].append(c2)
        time_vals["P2L+CVXPy"].append(t2)

        print(f"[P2L+CVXPy]  obj={obj2:.6e}  |T|={len(T2):4d} ({c2:.3f})  lam={lam2:.3e}  ||w||={np.linalg.norm(w2):.3e}  "
              f"acc={a2:.4f}  union={u2:.4f}  time={t2:.3f}s (solve={st2.solve_time:.3f}s, iters={st2.outer_iters})")


        w3, lam3, T3, obj3, st3 = p2l_projected_trust_region_batch_polished_T_only(
            X_train, y_train,
            kappa=kappa, rho=rho, tau=tau,
            stop_quantile=0.995,
            add_batch=10,
            max_add=proj_max_add,
            K_inner=30,
            eta0=0.25,
            recent_buffer=10,
            inner_batch_size=512,
            hard_step_prob=0.35,
            do_polish=True,
            polish_steps=3000,
            polish_batch=512,
            polish_eta0=0.05,
            inner_budget_exponent=0.5,
            candidate_batch_sizes=(8, 16, 32, 64, 128),
            bootstrap_outer_iters=8,
            bootstrap_batch=8,
            bootstrap_min_T=512,
            alpha_low_rho=0.10,
            alpha_mid_rho=0.15,
            alpha_high_rho=0.25,
            trust_eta_low=0.25,
            trust_eta_high=0.75,
            trust_shrink=0.5,
            trust_grow=1.5,
            batch_cap_init=16,
            max_batch_absolute=128,
            max_batch_fraction_of_T=0.25,
            monitor_top_q=64,
            debug_print=False,
            eval_full_objective=True,
        )

        u3 = union_metric(X_train, y_train, w3)
        a3 = float(np.mean(predict_linear(X_test, w3) == y_test))
        c3 = len(T3) / N_train
        t3 = st3.total_time

        obj_vals["Projected"].append(obj3)
        union_vals["Projected"].append(u3)
        acc_vals["Projected"].append(a3)
        comp_vals["Projected"].append(c3)
        time_vals["Projected"].append(t3)

        print(f"[Projected]  obj={obj3:.6e}  |T|={len(T3):4d} ({c3:.3f})  lam={lam3:.3e}  ||w||={np.linalg.norm(w3):.3e}  "
              f"acc={a3:.4f}  union={u3:.4f}  time={t3:.3f}s (iters={st3.outer_iters})")


    def plot_three(y_dict, ylabel, title, logx=True, logy=False):
        plt.figure(figsize=(8, 4.5))
        for m in methods:
            plt.plot(rho_values, y_dict[m], marker="o", label=m)
        if logx:
            plt.xscale("log")
        if logy:
            plt.yscale("log")
        plt.xlabel(r"$\rho$")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.show()


    plot_three(obj_vals, ylabel=r"Objective $J(w,\lambda)$", title="Objective vs $\\rho$", logx=True, logy=False)


    plot_three(union_vals, ylabel="Union metric", title="Union metric vs $\\rho$", logx=True, logy=False)


    plot_three(acc_vals, ylabel="Test accuracy", title="Test accuracy vs $\\rho$", logx=True, logy=False)


    plot_three(comp_vals, ylabel=r"Compression ratio $|T|/N_{\mathrm{train}}$", title="Compression vs $\\rho$", logx=True, logy=False)


    plot_three(time_vals, ylabel="Time (seconds)", title="Runtime vs $\\rho$", logx=True, logy=False)


if __name__ == "__main__":
    main()
