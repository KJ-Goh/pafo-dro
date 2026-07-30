#!/usr/bin/env python3


from __future__ import annotations

import csv
import io
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import minimize
import cvxpy as cp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use(os.environ["MPLBACKEND"], force=True)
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
    residual_budget_batch_cap,
    selected_history_shock_bound,
    selected_history_worst_case_shock,
    shock_batch_cap,
    stationarity_shock,
    unconstrained_oracle_residual,
    worst_case_stationarity_shock,
)


def predict(X, beta, bias):
    return X @ beta + bias

def pack(beta, bias):
    return np.concatenate([np.asarray(beta, dtype=np.float64).reshape(-1), np.array([bias], dtype=np.float64)])


def unpack(theta):
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    return theta[:-1], float(theta[-1])


def project_theta_radius(theta, theta_radius: float | None = None):
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    if theta_radius is None:
        return theta
    radius = float(theta_radius)
    if radius <= 0.0:
        raise ValueError("theta_radius must be positive.")
    norm = float(np.linalg.norm(theta))
    if norm > radius:
        theta = theta * (radius / max(norm, 1.0e-24))
    return theta


@dataclass
class TimerStats:
    total_time: float = 0.0
    construct_time: float = 0.0
    solve_time: float = 0.0
    anchor_time: float = 0.0
    anchor_solve_time: float = 0.0
    layer_time: float = 0.0
    score_time: float = 0.0
    select_time: float = 0.0
    polish_time: float = 0.0
    outer_iters: int = 0
    solve_calls: int = 0
    trust_shrinks: int = 0
    trust_grows: int = 0
    batch_sizes: list[int] = field(default_factory=list)
    trust_ratios: list[float] = field(default_factory=list)

    background_size: int = 0
    background_overlap: int = 0
    background_only_size: int = 0
    effective_size: int = 0
    effective_ratio: float = 0.0

    used_solver: str = ""
    cvxpy_status: str = ""
    selected_polish_mode: str = ""
    final_polish_mode: str = ""


def _try_cvxpy_solve(prob, solver_preference: str = "MOSEK", verbose: bool = False):
    tried = []
    candidates = []
    if solver_preference is not None:
        candidates.append(str(solver_preference).upper())
    candidates.extend(["CLARABEL", "ECOS", "SCS"])

    installed = set(cp.installed_solvers())
    for solver in candidates:
        if solver in tried or solver not in installed:
            continue
        tried.append(solver)
        try:
            if solver == "SCS":
                prob.solve(solver=solver, verbose=verbose, eps=1e-4, max_iters=30000)
            else:
                prob.solve(solver=solver, verbose=verbose)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return solver
        except Exception:
            continue

    raise RuntimeError(
        f"CVXPy failed to solve problem. Tried installed solvers: {tried}; status={prob.status}"
    )


def load_uci_superconductivity(
    random_state: int = 0,
    test_size: float = 0.2,
    max_samples: Optional[int] = None,
):
    import os
    import pandas as pd

    script_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(script_dir, "superconductivty+data", "train.csv"),
        os.path.join(script_dir, "superconductivity+data", "train.csv"),
        os.path.join(script_dir, "superconductivty data", "train.csv"),
        os.path.join(script_dir, "superconductivity data", "train.csv"),
        os.path.join(script_dir, "train.csv"),
    ]

    csv_path = next((path for path in possible_paths if os.path.exists(path)), None)

    if csv_path is not None:
        print(f"Loading local UCI Superconductivity data from: {csv_path}")
        df = pd.read_csv(csv_path)
        if "critical_temp" not in df.columns:
            raise ValueError("Expected column 'critical_temp' in UCI Superconductivity train.csv")
        y = df["critical_temp"].to_numpy(dtype=np.float64)
        X = df.drop(columns=["critical_temp"]).to_numpy(dtype=np.float64)
    else:
        raise FileNotFoundError("No local Superconductivity train.csv found. Configure dataset.local_path in pafo_dro.")

    if max_samples is not None and max_samples < X.shape[0]:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(X.shape[0], size=max_samples, replace=False)
        X = X[idx]
        y = y[idx]

    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train = x_scaler.fit_transform(X_train)
    X_test = x_scaler.transform(X_test)

    y_train = y_scaler.fit_transform(y_train_raw.reshape(-1, 1)).reshape(-1)
    y_test = y_scaler.transform(y_test_raw.reshape(-1, 1)).reshape(-1)

    return X_train, X_test, y_train, y_test, y_train_raw, y_test_raw, y_scaler


def _fit_reference_least_squares(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    X_aug = np.column_stack([X, np.ones(X.shape[0])])
    d_aug = X_aug.shape[1]
    A = X_aug.T @ X_aug + float(ridge) * np.eye(d_aug)
    b = X_aug.T @ y
    try:
        theta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(A, b, rcond=None)[0]
    return theta[:-1].astype(np.float64), float(theta[-1])


def apply_eps_regression_training_attack(
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    attack_mode: str = "gaussian_tube_boundary_target",
    gaussian_feature_std: float = 0.25,
    random_target_fraction: float = 0.10,
    random_target_std: float = 2.0,
    tube_boundary_fraction: float = 0.10,
    tube_attack_strength: Optional[float] = None,
    leverage_fraction: float = 0.10,
    leverage_target_strength: float = 2.0,
    outlier_fraction: float = 0.0,
    outlier_x_scale: float = 3.0,
    outlier_y_scale: float = 5.0,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    X_clean = np.asarray(X, dtype=np.float64)
    y_clean = np.asarray(y, dtype=np.float64).reshape(-1)
    X_corrupt = X_clean.copy()
    y_corrupt = y_clean.copy()
    n, d = X_corrupt.shape

    attack_mode = str(attack_mode or "clean").lower()
    valid_modes = {
        "clean",
        "gaussian",
        "random_target",
        "gaussian_random_target",
        "tube_boundary_target",
        "gaussian_tube_boundary_target",
        "leverage_target",
        "outlier_injection",
        "gaussian_tube_boundary_outlier",
    }
    if attack_mode not in valid_modes:
        raise ValueError(f"Unknown attack_mode={attack_mode!r}. Expected one of {sorted(valid_modes)}")

    if tube_attack_strength is None:


        tube_attack_strength = max(2.0 * float(epsilon), 1.0)

    random_idx = np.array([], dtype=int)
    tube_idx = np.array([], dtype=int)
    leverage_idx = np.array([], dtype=int)
    num_outliers = 0
    ref_rmse = 0.0
    ref_tube_violation = 0.0


    if attack_mode in {"tube_boundary_target", "gaussian_tube_boundary_target", "gaussian_tube_boundary_outlier"}:
        beta_ref, bias_ref = _fit_reference_least_squares(X_clean, y_clean)
        residuals_ref = X_clean @ beta_ref + bias_ref - y_clean
        ref_rmse = float(np.sqrt(np.mean(residuals_ref * residuals_ref)))
        ref_tube_violation = float(np.mean(np.abs(residuals_ref) > float(epsilon)))
        m = int(round(float(tube_boundary_fraction) * n))
        m = max(0, min(n, m))
        if m > 0:


            boundary_score = np.abs(np.abs(residuals_ref) - float(epsilon))
            tube_idx = np.argsort(boundary_score)[:m].astype(int)
            direction = np.sign(residuals_ref[tube_idx])
            zero = direction == 0.0
            if np.any(zero):
                direction[zero] = rng.choice([-1.0, 1.0], size=int(np.sum(zero)))
            y_corrupt[tube_idx] -= direction * float(tube_attack_strength)

    if attack_mode in {"random_target", "gaussian_random_target"}:
        m = int(round(float(random_target_fraction) * n))
        m = max(0, min(n, m))
        if m > 0:
            random_idx = rng.choice(n, size=m, replace=False).astype(int)
            y_corrupt[random_idx] += rng.normal(0.0, float(random_target_std), size=m)

    if attack_mode == "leverage_target":
        m = int(round(float(leverage_fraction) * n))
        m = max(0, min(n, m))
        if m > 0:
            leverage_score = np.linalg.norm(X_clean, axis=1)
            leverage_idx = np.argsort(leverage_score)[-m:].astype(int)
            signs = rng.choice([-1.0, 1.0], size=m)
            y_corrupt[leverage_idx] += signs * float(leverage_target_strength)

    if attack_mode in {"gaussian", "gaussian_random_target", "gaussian_tube_boundary_target", "gaussian_tube_boundary_outlier"}:
        if float(gaussian_feature_std) > 0.0:
            X_corrupt += rng.normal(0.0, float(gaussian_feature_std), size=X_corrupt.shape)

    if attack_mode in {"outlier_injection", "gaussian_tube_boundary_outlier"}:
        num_outliers = int(round(float(outlier_fraction) * n))
        num_outliers = max(0, num_outliers)
        if num_outliers > 0:
            X_out = rng.normal(0.0, float(outlier_x_scale), size=(num_outliers, d))
            y_out = rng.normal(0.0, float(outlier_y_scale), size=num_outliers)
            X_corrupt = np.vstack([X_corrupt, X_out])
            y_corrupt = np.concatenate([y_corrupt, y_out])

    info = {
        "attack_mode": attack_mode,
        "seed": int(seed),
        "gaussian_feature_std": float(gaussian_feature_std) if "gaussian" in attack_mode else 0.0,
        "random_target_fraction": float(random_target_fraction) if random_idx.size else 0.0,
        "random_target_std": float(random_target_std) if random_idx.size else 0.0,
        "num_random_target_corruptions": int(random_idx.size),
        "tube_boundary_fraction": float(tube_boundary_fraction) if tube_idx.size else 0.0,
        "tube_attack_strength": float(tube_attack_strength) if tube_idx.size else 0.0,
        "num_tube_boundary_corruptions": int(tube_idx.size),
        "leverage_fraction": float(leverage_fraction) if leverage_idx.size else 0.0,
        "leverage_target_strength": float(leverage_target_strength) if leverage_idx.size else 0.0,
        "num_leverage_corruptions": int(leverage_idx.size),
        "outlier_fraction": float(outlier_fraction) if num_outliers else 0.0,
        "num_outliers": int(num_outliers),
        "outlier_x_scale": float(outlier_x_scale) if num_outliers else 0.0,
        "outlier_y_scale": float(outlier_y_scale) if num_outliers else 0.0,
        "reference_clean_rmse_std": float(ref_rmse),
        "reference_clean_tube_violation": float(ref_tube_violation),
    }
    return X_corrupt, y_corrupt, info


def epsilon_insensitive_loss_and_psi(residuals: np.ndarray, epsilon: float):
    residuals = np.asarray(residuals, dtype=np.float64)
    abs_r = np.abs(residuals)
    excess = abs_r - float(epsilon)
    loss = np.maximum(0.0, excess)
    psi = np.zeros_like(residuals, dtype=np.float64)
    active = excess > 0.0
    psi[active] = np.sign(residuals[active])
    return loss, psi


epsilon_insensitive_loss_and_psi = epsilon_insensitive_loss_and_psi


def robust_linreg_objective(X, y, beta, bias, rho, delta, l2=0.0) -> float:
    epsilon = float(delta)
    residuals = X @ beta + bias - y
    losses, _ = epsilon_insensitive_loss_and_psi(residuals, epsilon)
    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)

    return float(np.mean(losses) + rho * radius + 0.5 * l2 * np.dot(beta, beta))


def robust_linreg_grad(X, y, beta, bias, rho, delta, l2=0.0):
    epsilon = float(delta)
    n = max(1, X.shape[0])
    residuals = X @ beta + bias - y
    _, psi = epsilon_insensitive_loss_and_psi(residuals, epsilon)
    grad_beta = (X.T @ psi) / n
    grad_bias = float(np.mean(psi))

    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    grad_beta += rho * beta / radius
    if l2 > 0:
        grad_beta += l2 * beta

    return grad_beta, grad_bias


def per_sample_epsilon_losses(X, y, beta, bias, delta):
    residuals = X @ beta + bias - y
    losses, _ = epsilon_insensitive_loss_and_psi(residuals, delta)
    return losses


def per_sample_epsilon_subgradients(X, y, beta, bias, delta):
    residuals = X @ beta + bias - y
    _, psi = epsilon_insensitive_loss_and_psi(residuals, delta)
    return np.column_stack([psi[:, None] * X, psi])


def per_sample_active_scores(X, y, beta, bias, delta, score_mode: str = "tube_excess"):
    residuals = X @ beta + bias - y
    abs_r = np.abs(residuals)
    losses, psi = epsilon_insensitive_loss_and_psi(residuals, delta)

    if score_mode == "abs_residual":
        return abs_r
    if score_mode in ("epsilon_loss", "tube_excess", "eps_loss"):
        return losses
    if score_mode == "tube_indicator":
        return (losses > 0.0).astype(np.float64)
    if score_mode == "influence_norm":
        x_aug_norm = np.sqrt(np.sum(X * X, axis=1) + 1.0)
        return np.abs(psi) * x_aug_norm
    if score_mode in ("huber_loss", "clipped_residual"):

        return losses

    raise ValueError(
        "Unknown score_mode. Expected one of: 'tube_excess', 'epsilon_loss', "
        "'abs_residual', 'tube_indicator', 'influence_norm'."
    )


def solve_full_cvxpy(
    X,
    y,
    rho,
    delta,
    l2=1e-8,
    theta0=None,
    solver_preference: str = "MOSEK",
    verbose: bool = False,
    theta_radius: float | None = None,
):
    n, d = X.shape
    epsilon = float(delta)
    beta = cp.Variable(d)
    bias = cp.Variable()
    residuals = X @ beta + bias - y

    eps_loss_term = cp.sum(cp.pos(cp.abs(residuals) - epsilon)) / n
    dro_reg = rho * cp.norm(cp.hstack([beta, np.array([1.0])]), 2)
    ridge = 0.5 * l2 * cp.sum_squares(beta)

    constraints = []
    if theta_radius is not None:
        constraints.append(cp.norm(cp.hstack([beta, bias]), 2) <= float(theta_radius))
    prob = cp.Problem(cp.Minimize(eps_loss_term + dro_reg + ridge), constraints)

    if theta0 is not None:
        beta0, bias0 = unpack(theta0)
        beta.value = beta0
        bias.value = bias0
    else:
        beta.value = np.zeros(d, dtype=np.float64)
        bias.value = 0.0

    t0 = time.perf_counter()
    used_solver = _try_cvxpy_solve(prob, solver_preference=solver_preference, verbose=verbose)
    solve_time = time.perf_counter() - t0

    beta_val = np.asarray(beta.value, dtype=np.float64).reshape(-1)
    bias_val = float(bias.value)
    obj = robust_linreg_objective(X, y, beta_val, bias_val, rho, delta, l2=l2)
    return beta_val, bias_val, float(obj), solve_time, used_solver, prob.status


def solve_full_lbfgs(X, y, rho, delta, l2=1e-8, theta0=None, maxiter=1000):
    n, d = X.shape
    if theta0 is None:
        theta0 = np.zeros(d + 1, dtype=np.float64)

    def fun(theta):
        beta, bias = unpack(theta)
        return robust_linreg_objective(X, y, beta, bias, rho, delta, l2=l2)

    def jac(theta):
        beta, bias = unpack(theta)
        gb, gbias = robust_linreg_grad(X, y, beta, bias, rho, delta, l2=l2)
        return pack(gb, gbias)

    t0 = time.perf_counter()
    res = minimize(
        fun,
        theta0,
        jac=jac,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-8, "maxls": 50},
    )
    solve_time = time.perf_counter() - t0
    beta, bias = unpack(res.x)
    return beta, bias, float(res.fun), solve_time, res


def estimate_lipschitz_for_gradient_step(X, rho, delta, l2):
    n = max(1, X.shape[0])
    X_aug = np.column_stack([X, np.ones(X.shape[0])])
    sigma_max = np.linalg.norm(X_aug, ord=2)
    L_data = sigma_max ** 2 / n
    return float(L_data + rho + l2 + 1e-12)


def gradient_steps_on_T(
    X,
    y,
    T_idx,
    beta,
    bias,
    rho,
    delta,
    steps=10,
    l2=1e-8,
    step_scale=0.8,
    inner_batch_size: Optional[int] = 2048,
    rng: Optional[np.random.Generator] = None,
    L_est: Optional[float] = None,
):
    if T_idx.size == 0:
        return beta, bias

    if rng is None:
        rng = np.random.default_rng(0)

    if L_est is None:

        L_est = estimate_lipschitz_for_gradient_step(X, rho, delta, l2)
    eta = step_scale / max(float(L_est), 1e-12)

    beta = beta.copy()
    bias = float(bias)
    M = int(T_idx.size)

    for _ in range(steps):
        if inner_batch_size is None or inner_batch_size <= 0 or M <= inner_batch_size:
            idx = T_idx
        else:
            idx = T_idx[rng.integers(0, M, size=int(inner_batch_size))]

        gb, gbias = robust_linreg_grad(X[idx], y[idx], beta, bias, rho, delta, l2=l2)
        beta -= eta * gb
        bias -= eta * gbias

    return beta, bias


def gradient_steps_on_T_mixed(
    X,
    y,
    T_idx,
    new_points,
    recent_buffer_idx,
    beta,
    bias,
    rho,
    delta,
    steps=25,
    l2=1e-8,
    step_scale=0.8,
    inner_batch_size: Optional[int] = 4096,
    hard_step_prob: float = 0.35,
    new_point_prob: float = 0.70,
    hard_batch_size: int = 256,
    rng: Optional[np.random.Generator] = None,
    L_est: Optional[float] = None,
):
    if T_idx.size == 0 or steps <= 0:
        return beta, bias

    if rng is None:
        rng = np.random.default_rng(0)

    if L_est is None:
        L_est = estimate_lipschitz_for_gradient_step(X, rho, delta, l2)
    eta = step_scale / max(float(L_est), 1e-12)

    beta = beta.copy()
    bias = float(bias)

    T_idx = np.asarray(T_idx, dtype=int)
    new_points = np.asarray(new_points, dtype=int)
    recent_buffer_idx = np.asarray(recent_buffer_idx, dtype=int)
    M = int(T_idx.size)

    for _ in range(int(steps)):
        if rng.random() < hard_step_prob:


            if new_points.size > 0 and rng.random() < new_point_prob:
                source = new_points
            elif recent_buffer_idx.size > 0:
                source = recent_buffer_idx
            else:
                source = T_idx

            bsz = min(int(hard_batch_size), int(source.size))
            if bsz <= 0:
                idx = T_idx[rng.integers(0, M, size=min(int(inner_batch_size), M))]
            else:

                idx = source[rng.integers(0, source.size, size=bsz)]
        else:
            if inner_batch_size is None or inner_batch_size <= 0 or M <= inner_batch_size:
                idx = T_idx
            else:
                idx = T_idx[rng.integers(0, M, size=int(inner_batch_size))]

        gb, gbias = robust_linreg_grad(X[idx], y[idx], beta, bias, rho, delta, l2=l2)
        beta -= eta * gb
        bias -= eta * gbias

    return beta, bias


def polish_T_only_minibatch_decayed(
    X,
    y,
    T_idx,
    beta,
    bias,
    rho,
    delta,
    steps: int = 3000,
    l2: float = 1e-8,
    batch_size: Optional[int] = 4096,
    eta0: float = 0.05,
    rng: Optional[np.random.Generator] = None,
):
    if T_idx.size == 0 or steps <= 0:
        return beta, bias

    if rng is None:
        rng = np.random.default_rng(0)

    beta = beta.copy()
    bias = float(bias)
    M = int(T_idx.size)

    for t in range(int(steps)):
        if batch_size is None or batch_size <= 0 or M <= batch_size:
            idx = T_idx
        else:
            idx = T_idx[rng.integers(0, M, size=int(batch_size))]

        gb, gbias = robust_linreg_grad(X[idx], y[idx], beta, bias, rho, delta, l2=l2)
        eta = float(eta0) / np.sqrt(float(t + 1))
        beta -= eta * gb
        bias -= eta * gbias

    return beta, bias


def polish_T_only_adam(
    X,
    y,
    T_idx,
    beta,
    bias,
    rho,
    delta,
    steps: int = 1500,
    l2: float = 1e-8,
    batch_size: Optional[int] = 4096,
    lr: float = 1e-2,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    lr_decay: float = 0.0,
    early_stop_every: Optional[int] = None,
    early_stop_patience: int = 3,
    early_stop_rel_tol: float = 1e-4,
    rng: Optional[np.random.Generator] = None,
):
    if T_idx.size == 0 or steps <= 0:
        return beta, bias

    if rng is None:
        rng = np.random.default_rng(0)

    beta = beta.copy()
    bias = float(bias)
    M = int(T_idx.size)

    theta = pack(beta, bias)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)

    for t in range(1, int(steps) + 1):
        if batch_size is None or batch_size <= 0 or M <= batch_size:
            idx = T_idx
        else:
            idx = T_idx[rng.integers(0, M, size=int(batch_size))]

        gb, gbias = robust_linreg_grad(X[idx], y[idx], beta, bias, rho, delta, l2=l2)
        g = pack(gb, gbias)

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)

        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)

        lr_t = float(lr) / np.sqrt(1.0 + float(lr_decay) * (t - 1))
        theta -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

        beta, bias = unpack(theta)

    return beta, bias


def polish_mixed_adam(
    X,
    y,
    T_idx,
    background_idx,
    beta,
    bias,
    rho,
    delta,
    steps: int = 1000,
    l2: float = 1e-8,
    batch_T: Optional[int] = 2048,
    batch_bg: Optional[int] = 2048,
    omega_T: float = 0.6,
    lr: float = 5e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    lr_decay: float = 0.0,
    early_stop_every: Optional[int] = None,
    early_stop_patience: int = 3,
    early_stop_rel_tol: float = 1e-4,
    rng: Optional[np.random.Generator] = None,
):
    if T_idx.size == 0 or steps <= 0:
        return beta, bias

    if rng is None:
        rng = np.random.default_rng(0)

    T_idx = np.asarray(T_idx, dtype=int)
    background_idx = np.asarray(background_idx, dtype=int)
    if background_idx.size == 0:
        background_idx = T_idx

    omega_T = float(np.clip(omega_T, 0.0, 1.0))

    beta = beta.copy()
    bias = float(bias)
    theta = pack(beta, bias)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)

    MT = int(T_idx.size)
    MU = int(background_idx.size)


    monitor_every = None if early_stop_every is None else int(early_stop_every)
    use_early_stop = monitor_every is not None and monitor_every > 0 and int(early_stop_patience) > 0
    best_theta = theta.copy()
    best_obj = mixed_background_objective(
        X, y, T_idx, background_idx, beta, bias, rho, delta, l2=l2, omega_T=omega_T
    ) if use_early_stop else np.inf
    stale_checks = 0

    for t in range(1, int(steps) + 1):
        if batch_T is None or batch_T <= 0 or MT <= batch_T:
            idx_T = T_idx
        else:
            idx_T = T_idx[rng.integers(0, MT, size=int(batch_T))]

        if batch_bg is None or batch_bg <= 0 or MU <= batch_bg:
            idx_U = background_idx
        else:
            idx_U = background_idx[rng.integers(0, MU, size=int(batch_bg))]

        gb_T, gbias_T = robust_linreg_grad(X[idx_T], y[idx_T], beta, bias, rho, delta, l2=l2)
        gb_U, gbias_U = robust_linreg_grad(X[idx_U], y[idx_U], beta, bias, rho, delta, l2=l2)

        gb = omega_T * gb_T + (1.0 - omega_T) * gb_U
        gbias = omega_T * gbias_T + (1.0 - omega_T) * gbias_U
        g = pack(gb, gbias)

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)

        lr_t = float(lr) / np.sqrt(1.0 + float(lr_decay) * (t - 1))
        theta -= lr_t * m_hat / (np.sqrt(v_hat) + eps)
        beta, bias = unpack(theta)

        if use_early_stop and (t % monitor_every == 0 or t == int(steps)):
            obj_now = mixed_background_objective(
                X, y, T_idx, background_idx, beta, bias, rho, delta, l2=l2, omega_T=omega_T
            )
            rel_impr = (best_obj - obj_now) / max(abs(best_obj), 1e-12)
            if obj_now < best_obj:
                best_obj = float(obj_now)
                best_theta = theta.copy()
            if rel_impr >= float(early_stop_rel_tol):
                stale_checks = 0
            else:
                stale_checks += 1
                if stale_checks >= int(early_stop_patience):
                    theta = best_theta.copy()
                    beta, bias = unpack(theta)
                    break

    if use_early_stop:
        beta, bias = unpack(best_theta)
    return beta, bias

def mixed_background_objective(
    X,
    y,
    T_idx,
    background_idx,
    beta,
    bias,
    rho,
    delta,
    l2=1e-8,
    omega_T: float = 0.6,
) -> float:
    T_idx = np.asarray(T_idx, dtype=int)
    background_idx = np.asarray(background_idx, dtype=int)
    if T_idx.size == 0:
        return robust_linreg_objective(X, y, beta, bias, rho, delta, l2=l2)
    if background_idx.size == 0:
        background_idx = T_idx
    omega_T = float(np.clip(omega_T, 0.0, 1.0))

    losses_T, _ = epsilon_insensitive_loss_and_psi(X[T_idx] @ beta + bias - y[T_idx], delta)
    losses_U, _ = epsilon_insensitive_loss_and_psi(X[background_idx] @ beta + bias - y[background_idx], delta)
    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    return float(
        omega_T * np.mean(losses_T)
        + (1.0 - omega_T) * np.mean(losses_U)
        + rho * radius
        + 0.5 * l2 * float(np.dot(beta, beta))
    )


def mixed_background_grad(
    X,
    y,
    T_idx,
    background_idx,
    beta,
    bias,
    rho,
    delta,
    l2=1e-8,
    omega_T: float = 0.6,
):
    T_idx = np.asarray(T_idx, dtype=int)
    background_idx = np.asarray(background_idx, dtype=int)
    if background_idx.size == 0:
        background_idx = T_idx
    omega_T = float(np.clip(omega_T, 0.0, 1.0))


    rT = X[T_idx] @ beta + bias - y[T_idx]
    _, psi_T = epsilon_insensitive_loss_and_psi(rT, delta)
    grad_beta_T = (X[T_idx].T @ psi_T) / max(1, T_idx.size)
    grad_bias_T = float(np.mean(psi_T)) if T_idx.size else 0.0

    rU = X[background_idx] @ beta + bias - y[background_idx]
    _, psi_U = epsilon_insensitive_loss_and_psi(rU, delta)
    grad_beta_U = (X[background_idx].T @ psi_U) / max(1, background_idx.size)
    grad_bias_U = float(np.mean(psi_U)) if background_idx.size else 0.0

    grad_beta = omega_T * grad_beta_T + (1.0 - omega_T) * grad_beta_U
    grad_bias = omega_T * grad_bias_T + (1.0 - omega_T) * grad_bias_U

    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    grad_beta += rho * beta / radius
    if l2 > 0:
        grad_beta += l2 * beta
    return grad_beta, grad_bias


def polish_mixed_lbfgs(
    X,
    y,
    T_idx,
    background_idx,
    beta,
    bias,
    rho,
    delta,
    l2: float = 1e-8,
    omega_T: float = 0.6,
    maxiter: int = 80,
    ftol: float = 1e-9,
    gtol: float = 1e-6,
    maxls: int = 50,
):
    T_idx = np.asarray(T_idx, dtype=int)
    background_idx = np.asarray(background_idx, dtype=int)
    if T_idx.size == 0 or int(maxiter) <= 0:
        return beta, bias, mixed_background_objective(
            X, y, T_idx, background_idx, beta, bias, rho, delta, l2=l2, omega_T=omega_T
        ), None
    if background_idx.size == 0:
        background_idx = T_idx

    theta0 = pack(beta, bias)

    def fun(theta):
        beta_, bias_ = unpack(theta)
        return mixed_background_objective(
            X, y, T_idx, background_idx, beta_, bias_, rho, delta, l2=l2, omega_T=omega_T
        )

    def jac(theta):
        beta_, bias_ = unpack(theta)
        gb, gbias = mixed_background_grad(
            X, y, T_idx, background_idx, beta_, bias_, rho, delta, l2=l2, omega_T=omega_T
        )
        return pack(gb, gbias)

    res = minimize(
        fun,
        theta0,
        jac=jac,
        method="L-BFGS-B",
        options={"maxiter": int(maxiter), "ftol": float(ftol), "gtol": float(gtol), "maxls": int(maxls)},
    )
    beta_out, bias_out = unpack(res.x)
    return beta_out, bias_out, float(res.fun), res


def final_polish_validation_metric(
    X,
    y,
    val_idx,
    beta,
    bias,
    rho,
    delta,
    l2: float = 1e-8,
    metric: str = "epsilon",
) -> float:
    val_idx = np.asarray(val_idx, dtype=int)
    if val_idx.size == 0:
        val_idx = np.arange(X.shape[0], dtype=int)
    r = X[val_idx] @ beta + bias - y[val_idx]
    metric = str(metric).lower()
    if metric in ("rmse", "mse_sqrt"):
        return float(np.sqrt(np.mean(r * r)))
    if metric == "mae":
        return float(np.mean(np.abs(r)))
    if metric in ("tail", "tube_violation_frac", "violation"):
        return float(np.mean(np.abs(r) > float(delta)))
    if metric in ("epsilon", "eps", "huber", "robust", "objective", "val_obj"):
        losses, _ = epsilon_insensitive_loss_and_psi(r, delta)
        radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
        return float(np.mean(losses) + rho * radius + 0.5 * l2 * float(np.dot(beta, beta)))
    raise ValueError("hybrid_validation_metric must be one of: 'epsilon', 'rmse', 'mae', 'tail'.")


def full_robust_regression_cvxpy(
    X,
    y,
    rho,
    delta,
    l2=1e-8,
    solver_preference: str = "MOSEK",
    verbose: bool = False,
    theta_radius: float | None = None,
):
    stats = TimerStats()
    t0 = time.perf_counter()
    beta, bias, obj, solve_time, used_solver, status = solve_full_cvxpy(
        X, y, rho, delta, l2=l2, solver_preference=solver_preference, verbose=verbose,
        theta_radius=theta_radius,
    )
    stats.solve_time = solve_time
    stats.solve_calls = 1
    stats.total_time = time.perf_counter() - t0

    stats.used_solver = used_solver
    stats.cvxpy_status = status
    return beta, bias, obj, stats


def _weighted_epsilon_objective_cvxpy(
    X,
    y,
    weights,
    rho,
    delta,
    l2=1e-8,
    theta0=None,
    solver_preference: str = "MOSEK",
    verbose: bool = False,
    theta_radius: float | None = None,
):
    n, d = X.shape
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if weights.shape[0] != n:
        raise ValueError("weights must have one entry per selected row")
    if np.any(weights < -1e-15):
        raise ValueError("weights must be non-negative")
    wsum = float(np.sum(weights))
    if not np.isfinite(wsum) or wsum <= 0:
        raise ValueError("weights must have positive finite sum")
    weights = weights / wsum

    beta = cp.Variable(d)
    bias = cp.Variable()
    residuals = X @ beta + bias - y

    epsilon = float(delta)
    weighted_eps_loss = cp.sum(cp.multiply(weights, cp.pos(cp.abs(residuals) - epsilon)))
    dro_reg = rho * cp.norm(cp.hstack([beta, np.array([1.0])]), 2)
    ridge = 0.5 * l2 * cp.sum_squares(beta)
    constraints = []
    if theta_radius is not None:
        constraints.append(cp.norm(cp.hstack([beta, bias]), 2) <= float(theta_radius))
    prob = cp.Problem(cp.Minimize(weighted_eps_loss + dro_reg + ridge), constraints)

    if theta0 is not None:
        beta0, bias0 = unpack(theta0)
        beta.value = beta0
        bias.value = bias0
    else:
        beta.value = np.zeros(d, dtype=np.float64)
        bias.value = 0.0

    t0 = time.perf_counter()
    used_solver = _try_cvxpy_solve(prob, solver_preference=solver_preference, verbose=verbose)
    solve_time = time.perf_counter() - t0

    beta_val = np.asarray(beta.value, dtype=np.float64).reshape(-1)
    bias_val = float(bias.value)
    return beta_val, bias_val, solve_time, used_solver, prob.status


def construct_uniform_weighted_coreset(n: int, coreset_ratio: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    s = int(max(1, min(n, round(float(coreset_ratio) * n))))
    idx = rng.choice(n, size=s, replace=False)
    weights = np.full(s, 1.0 / s, dtype=np.float64)
    return np.asarray(idx, dtype=int), weights


def construct_epsilon_dualcore_layer_coreset(
    X,
    y,
    delta: float,
    coreset_ratio: float,
    seed: int = 0,
    theta_anchor=None,
    min_per_nonempty_cell: int = 1,
):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    s_target = int(max(1, min(n, round(float(coreset_ratio) * n))))

    if theta_anchor is None:
        beta_anchor = np.zeros(d, dtype=np.float64)
        bias_anchor = 0.0
    else:
        beta_anchor, bias_anchor = unpack(theta_anchor)

    anchor_resid = X @ beta_anchor + bias_anchor - y
    anchor_losses, _ = epsilon_insensitive_loss_and_psi(anchor_resid, delta)
    anchor_losses = np.asarray(anchor_losses, dtype=np.float64)


    positive = anchor_losses[anchor_losses > 0]
    if positive.size == 0 or not np.isfinite(anchor_losses).all():
        return construct_uniform_weighted_coreset(n, coreset_ratio, seed=seed)

    A = float(np.mean(anchor_losses))
    if A <= 0 or not np.isfinite(A):
        A = float(np.mean(positive))
    if A <= 0 or not np.isfinite(A):
        return construct_uniform_weighted_coreset(n, coreset_ratio, seed=seed)


    N_layers = int(np.ceil(np.log2(max(2, n))))
    layer_ids = np.zeros(n, dtype=int)
    mask = anchor_losses > A
    layer_ids[mask] = np.minimum(
        np.floor(np.log2(anchor_losses[mask] / A)).astype(int) + 1,
        N_layers,
    )

    cells = []
    for ell in range(N_layers + 1):
        cell = np.where(layer_ids == ell)[0]
        if cell.size > 0:
            cells.append(cell)

    if len(cells) == 0:
        return construct_uniform_weighted_coreset(n, coreset_ratio, seed=seed)


    num_cells = len(cells)
    if s_target < num_cells:

        cell_sizes = np.array([c.size for c in cells], dtype=np.float64)
        chosen_cells = rng.choice(num_cells, size=s_target, replace=False, p=cell_sizes / cell_sizes.sum())
        cells = [cells[i] for i in chosen_cells]
        num_cells = len(cells)

    cell_sizes = np.array([c.size for c in cells], dtype=int)
    alloc = np.full(num_cells, int(min_per_nonempty_cell), dtype=int)
    alloc = np.minimum(alloc, cell_sizes)
    remaining = max(0, s_target - int(np.sum(alloc)))

    if remaining > 0:
        props = remaining * cell_sizes / max(1, int(np.sum(cell_sizes)))
        extra = np.floor(props).astype(int)
        extra = np.minimum(extra, cell_sizes - alloc)
        alloc += extra
        leftover = s_target - int(np.sum(alloc))
        if leftover > 0:
            frac_order = np.argsort(props - np.floor(props))[::-1]
            for j in frac_order:
                if leftover <= 0:
                    break
                room = int(cell_sizes[j] - alloc[j])
                if room <= 0:
                    continue
                add = min(room, leftover)
                alloc[j] += add
                leftover -= add

    selected = []
    weights = []
    for cell, q in zip(cells, alloc):
        q = int(min(max(0, q), cell.size))
        if q <= 0:
            continue
        take = rng.choice(cell, size=q, replace=False)
        selected.append(take)

        weights.append(np.full(q, cell.size / (n * q), dtype=np.float64))

    if not selected:
        return construct_uniform_weighted_coreset(n, coreset_ratio, seed=seed)

    idx = np.concatenate(selected).astype(int)
    w = np.concatenate(weights).astype(np.float64)
    w = w / float(np.sum(w))
    return idx, w


def cal_sample_base_paper(coreset_size: int, N_layers: int, k: float = 1.0) -> int:
    coreset_size = int(max(1, coreset_size))
    N_layers = int(max(0, N_layers))
    all_size = 0.0
    for i in range(N_layers + 1):
        all_size += float((1.0 + 1.0 / (np.power(2.0, i) * k)) ** 2)
    return int(np.floor(coreset_size / max(all_size, 1e-12)))


def epsilon_query_h_paper(X, y, beta, b_val, delta):
    y_pred = np.dot(X, beta) + b_val
    z = np.absolute(y_pred - np.asarray(y).reshape(-1))
    return np.maximum(0.0, z - float(delta))


def epsilon_coreset_paper_exact(X, y, coreset_size, beta, b_val, delta, seed: int = 0, quiet: bool = True):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    y_col = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    n, d = X.shape
    coreset_size = int(max(1, min(n, round(float(coreset_size)))))

    f = np.asarray(epsilon_query_h_paper(X, y_col.squeeze(), beta, b_val, delta), dtype=np.float64).reshape(-1)
    if (not np.all(np.isfinite(f))) or np.max(f) <= 0.0 or np.mean(f) <= 0.0:
        idx, prob_w = construct_uniform_weighted_coreset(n, coreset_size / max(1, n), seed=seed)
        return idx, prob_w * n, {"N_layers": 0, "sample_base": coreset_size, "layer_sizes": [], "layer_samples": []}

    X_aug = np.hstack((X, y_col))
    L_max = float(np.max(f, axis=0))
    H = float(np.sum(f, axis=0) / n)

    ratio = max(L_max / max(H, 1e-300), 1.0)
    N_layers = int(np.ceil(np.log2(ratio)))
    N_layers = max(0, N_layers)

    kk = 1.0
    sample_base = cal_sample_base_paper(coreset_size=coreset_size, N_layers=N_layers, k=kk)

    selected_chunks = []
    weight_chunks = []
    layer_sizes = []
    layer_samples = []

    for i in range(1, N_layers + 1):
        index_i = np.array(np.where((f > H * pow(2.0, i - 1)) & (f <= H * pow(2.0, i))))[0]
        sample_num_i = int(sample_base * np.power(1.0 + 1.0 / (np.power(2.0, i) * kk), 2))
        layer_sizes.append(int(index_i.shape[0]))
        layer_samples.append(int(sample_num_i))
        if sample_num_i > 0 and index_i.shape[0] > 0:
            if sample_num_i <= index_i.shape[0]:
                choice = index_i[rng.permutation(index_i.shape[0])[:sample_num_i]]
                selected_chunks.append(X_aug[choice, :])
                weight_chunks.append(np.ones((sample_num_i, 1), dtype=np.float64) * (index_i.shape[0] / sample_num_i))
            else:
                selected_chunks.append(X_aug[index_i, :])
                weight_chunks.append(np.ones((len(index_i), 1), dtype=np.float64))
        if not quiet:
            print(f"layer{i}:{sample_num_i}")

    index_0 = np.array(np.where(f <= H))[0]
    already = int(sum(chunk.shape[0] for chunk in selected_chunks)) if selected_chunks else 0
    sample_num_0 = int(max(0, coreset_size - already))
    layer_sizes.append(int(index_0.shape[0]))
    layer_samples.append(int(sample_num_0))

    if sample_num_0 > 0 and index_0.shape[0] > 0:
        if sample_num_0 <= index_0.shape[0]:
            choice = index_0[rng.permutation(index_0.shape[0])[:sample_num_0]]
            selected_chunks.append(X_aug[choice, :])
            weight_chunks.append(np.ones((sample_num_0, 1), dtype=np.float64) * (index_0.shape[0] / sample_num_0))
        else:
            selected_chunks.append(X_aug[index_0, :])
            weight_chunks.append(np.ones((len(index_0), 1), dtype=np.float64))
    if not quiet:
        print(f"layer0:{sample_num_0}")

    if not selected_chunks:
        idx, prob_w = construct_uniform_weighted_coreset(n, coreset_size / max(1, n), seed=seed)
        return idx, prob_w * n, {"N_layers": N_layers, "sample_base": sample_base, "layer_sizes": layer_sizes, "layer_samples": layer_samples}

    coreset_aug = np.vstack(selected_chunks)
    paper_weights = np.vstack(weight_chunks).reshape(-1)


    raise RuntimeError("Internal sentinel: use epsilon_coreset_paper_exact_indices instead.")


def epsilon_coreset_paper_exact_indices(X, y, coreset_size, beta, b_val, delta, seed: int = 0, quiet: bool = True):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = X.shape
    coreset_size = int(max(1, min(n, round(float(coreset_size)))))

    f = np.asarray(epsilon_query_h_paper(X, y, beta, b_val, delta), dtype=np.float64).reshape(-1)
    if (not np.all(np.isfinite(f))) or np.max(f) <= 0.0 or np.mean(f) <= 0.0:
        idx, prob_w = construct_uniform_weighted_coreset(n, coreset_size / max(1, n), seed=seed)
        return idx, prob_w * n, {"N_layers": 0, "sample_base": coreset_size, "layer_sizes": [], "layer_samples": []}

    L_max = float(np.max(f, axis=0))
    H = float(np.sum(f, axis=0) / n)
    ratio = max(L_max / max(H, 1e-300), 1.0)
    N_layers = int(np.ceil(np.log2(ratio)))
    N_layers = max(0, N_layers)
    kk = 1.0
    sample_base = cal_sample_base_paper(coreset_size=coreset_size, N_layers=N_layers, k=kk)

    selected = []
    weight_chunks = []
    layer_sizes = []
    layer_samples = []

    for i in range(1, N_layers + 1):
        index_i = np.array(np.where((f > H * pow(2.0, i - 1)) & (f <= H * pow(2.0, i))))[0]
        sample_num_i = int(sample_base * np.power(1.0 + 1.0 / (np.power(2.0, i) * kk), 2))
        layer_sizes.append(int(index_i.shape[0]))
        layer_samples.append(int(sample_num_i))
        if sample_num_i > 0 and index_i.shape[0] > 0:
            if sample_num_i <= index_i.shape[0]:
                choice = index_i[rng.permutation(index_i.shape[0])[:sample_num_i]]
                selected.append(choice)
                weight_chunks.append(np.ones(sample_num_i, dtype=np.float64) * (index_i.shape[0] / sample_num_i))
            else:
                selected.append(index_i)
                weight_chunks.append(np.ones(len(index_i), dtype=np.float64))
        if not quiet:
            print(f"layer{i}:{sample_num_i}")

    index_0 = np.array(np.where(f <= H))[0]
    already = int(sum(chunk.shape[0] for chunk in selected)) if selected else 0
    sample_num_0 = int(max(0, coreset_size - already))
    layer_sizes.append(int(index_0.shape[0]))
    layer_samples.append(int(sample_num_0))
    if sample_num_0 > 0 and index_0.shape[0] > 0:
        if sample_num_0 <= index_0.shape[0]:
            choice = index_0[rng.permutation(index_0.shape[0])[:sample_num_0]]
            selected.append(choice)
            weight_chunks.append(np.ones(sample_num_0, dtype=np.float64) * (index_0.shape[0] / sample_num_0))
        else:
            selected.append(index_0)
            weight_chunks.append(np.ones(len(index_0), dtype=np.float64))
    if not quiet:
        print(f"layer0:{sample_num_0}")

    if not selected:
        idx, prob_w = construct_uniform_weighted_coreset(n, coreset_size / max(1, n), seed=seed)
        return idx, prob_w * n, {"N_layers": N_layers, "sample_base": sample_base, "layer_sizes": layer_sizes, "layer_samples": layer_samples}

    idx = np.concatenate(selected).astype(int)
    paper_weights = np.concatenate(weight_chunks).astype(np.float64)

    if idx.size > coreset_size:
        keep = rng.choice(idx.size, size=coreset_size, replace=False)
        idx = idx[keep]
        paper_weights = paper_weights[keep]
    diag = {
        "N_layers": N_layers,
        "sample_base": int(sample_base),
        "layer_sizes": layer_sizes,
        "layer_samples": layer_samples,
    }
    return idx, paper_weights, diag


def construct_epsilon_dualcore_paper_coreset(
    X,
    y,
    rho,
    delta: float,
    coreset_ratio: float,
    seed: int = 0,
    l2: float = 1e-8,
    solver_preference: str = "MOSEK",
    anchor_solver: str = "cvxpy",
    adam_steps: int = 2000,
    adam_lr: float = 5e-3,
):
    n = X.shape[0]
    s_target = int(max(1, min(n, round(float(coreset_ratio) * n))))
    diag = {}
    t_total = time.perf_counter()


    t0 = time.perf_counter()
    anchor_idx, anchor_weights = construct_uniform_weighted_coreset(n, coreset_ratio, seed=seed)
    if anchor_solver == "adam":
        beta_anchor, bias_anchor, _, anchor_solve_time = solve_weighted_coreset_adam(
            X[anchor_idx], y[anchor_idx], anchor_weights,
            rho=rho, delta=delta, l2=l2,
            theta0=None, steps=adam_steps, batch_size=None, lr=adam_lr, seed=seed,
        )
        anchor_used_solver = "Adam"
    else:
        beta_anchor, bias_anchor, anchor_solve_time, anchor_used_solver, anchor_status = _weighted_epsilon_objective_cvxpy(
            X[anchor_idx], y[anchor_idx], anchor_weights,
            rho=rho, delta=delta, l2=l2,
            theta0=None, solver_preference=solver_preference,
        )
        diag["anchor_status"] = anchor_status
    anchor_time = time.perf_counter() - t0


    t1 = time.perf_counter()
    idx, paper_weights, layer_diag = epsilon_coreset_paper_exact_indices(
        X, y, s_target, beta_anchor, bias_anchor, delta, seed=seed + 17, quiet=True
    )
    layer_time = time.perf_counter() - t1

    weights = np.asarray(paper_weights, dtype=np.float64).reshape(-1)
    weights = np.maximum(weights, 0.0)
    weights = weights / max(float(np.sum(weights)), 1e-300)

    diag.update(layer_diag)
    diag.update({
        "anchor_time": float(anchor_time),
        "anchor_solve_time": float(anchor_solve_time),
        "anchor_used_solver": str(anchor_used_solver),
        "layer_time": float(layer_time),
        "construct_time": float(time.perf_counter() - t_total),
        "anchor_size": int(anchor_idx.size),
    })
    return idx, weights, diag


def robust_linreg_grad_weighted(X, y, weights, beta, bias, rho, delta, l2=0.0):
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    wsum = float(np.sum(weights))
    if wsum <= 0 or not np.isfinite(wsum):
        raise ValueError("weights must have positive finite sum")
    weights = weights / wsum

    residuals = X @ beta + bias - y
    _, psi = epsilon_insensitive_loss_and_psi(residuals, delta)
    weighted_psi = weights * psi

    grad_beta = X.T @ weighted_psi
    grad_bias = float(np.sum(weighted_psi))

    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    grad_beta += rho * beta / radius
    if l2 > 0:
        grad_beta += l2 * beta
    return grad_beta, grad_bias


def weighted_robust_linreg_objective(X, y, weights, beta, bias, rho, delta, l2=0.0) -> float:
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / float(np.sum(weights))
    residuals = X @ beta + bias - y
    losses, _ = epsilon_insensitive_loss_and_psi(residuals, delta)
    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    return float(np.sum(weights * losses) + rho * radius + 0.5 * l2 * np.dot(beta, beta))


def solve_weighted_coreset_adam(
    X,
    y,
    weights,
    rho,
    delta,
    l2: float = 1e-8,
    theta0=None,
    steps: int = 2000,
    batch_size: Optional[int] = None,
    lr: float = 5e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    lr_decay: float = 0.0,
    seed: int = 0,
):
    n, d = X.shape
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if weights.shape[0] != n:
        raise ValueError("weights must have one entry per selected row")
    if np.any(weights < -1e-15):
        raise ValueError("weights must be non-negative")
    weights = np.maximum(weights, 0.0)
    weights = weights / float(np.sum(weights))

    if theta0 is None:
        theta = np.zeros(d + 1, dtype=np.float64)
    else:
        theta = np.asarray(theta0, dtype=np.float64).copy()

    beta, bias = unpack(theta)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    rng = np.random.default_rng(seed)

    full_batch = batch_size is None or batch_size <= 0 or int(batch_size) >= n
    probs = weights if not full_batch else None

    t0 = time.perf_counter()
    for t in range(1, int(steps) + 1):
        if full_batch:
            gb, gbias = robust_linreg_grad_weighted(X, y, weights, beta, bias, rho, delta, l2=l2)
        else:
            idx = rng.choice(n, size=int(batch_size), replace=True, p=probs)


            gb, gbias = robust_linreg_grad(X[idx], y[idx], beta, bias, rho, delta, l2=l2)

        g = pack(gb, gbias)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)
        lr_t = float(lr) / np.sqrt(1.0 + float(lr_decay) * (t - 1))
        theta -= lr_t * m_hat / (np.sqrt(v_hat) + eps)
        beta, bias = unpack(theta)

    solve_time = time.perf_counter() - t0
    weighted_obj = weighted_robust_linreg_objective(X, y, weights, beta, bias, rho, delta, l2=l2)
    return beta, bias, weighted_obj, solve_time


def weighted_coreset_adam_baseline(
    X,
    y,
    rho,
    delta,
    coreset_ratio: float = 0.50,
    coreset_kind: str = "dualcore_epsilon_layer",
    seed: int = 0,
    l2: float = 1e-8,
    theta_anchor=None,
    adam_steps: int = 2000,
    adam_batch_size: Optional[int] = None,
    adam_lr: float = 5e-3,
    adam_lr_decay: float = 0.0,
):
    n = X.shape[0]
    stats = TimerStats()
    t_total0 = time.perf_counter()

    t0 = time.perf_counter()
    if coreset_kind == "uniform":
        idx, weights = construct_uniform_weighted_coreset(n, coreset_ratio, seed=seed)
        stats.score_time = time.perf_counter() - t0
    elif coreset_kind == "dualcore_epsilon_layer":
        idx, weights = construct_epsilon_dualcore_layer_coreset(
            X, y, delta=delta, coreset_ratio=coreset_ratio, seed=seed, theta_anchor=theta_anchor
        )
        stats.score_time = time.perf_counter() - t0
    elif coreset_kind == "dualcore_epsilon_paper":
        idx, weights, diag = construct_epsilon_dualcore_paper_coreset(
            X, y, rho=rho, delta=delta, coreset_ratio=coreset_ratio, seed=seed,
            l2=l2, solver_preference="MOSEK", anchor_solver="cvxpy"
        )
        stats.score_time = float(diag.get("construct_time", time.perf_counter() - t0))
        stats.anchor_time = float(diag.get("anchor_time", 0.0))
        stats.anchor_solve_time = float(diag.get("anchor_solve_time", 0.0))
        stats.layer_time = float(diag.get("layer_time", 0.0))
        stats.anchor_used_solver = str(diag.get("anchor_used_solver", ""))
    else:
        raise ValueError("Unknown coreset_kind. Use 'uniform', 'dualcore_epsilon_layer', or 'dualcore_epsilon_paper'.")

    theta0 = theta_anchor
    beta, bias, weighted_obj, solve_time = solve_weighted_coreset_adam(
        X[idx], y[idx], weights,
        rho=rho, delta=delta, l2=l2,
        theta0=theta0,
        steps=adam_steps,
        batch_size=adam_batch_size,
        lr=adam_lr,
        lr_decay=adam_lr_decay,
        seed=seed,
    )

    stats.solve_time = solve_time
    stats.solve_calls = 1
    stats.total_time = time.perf_counter() - t_total0
    stats.used_solver = "Adam"
    stats.cvxpy_status = "solver-free"
    stats.effective_size = int(idx.size)
    stats.effective_ratio = float(idx.size / max(1, n))
    stats.adam_steps = int(adam_steps)
    stats.adam_batch_size = int(adam_batch_size or idx.size)
    stats.weighted_obj = float(weighted_obj)

    obj_full = robust_linreg_objective(X, y, beta, bias, rho, delta, l2=l2)
    return beta, bias, idx, weights, obj_full, stats

def weighted_coreset_cvxpy_baseline(
    X,
    y,
    rho,
    delta,
    coreset_ratio: float = 0.10,
    coreset_kind: str = "dualcore_epsilon_layer",
    seed: int = 0,
    l2: float = 1e-8,
    solver_preference: str = "MOSEK",
    theta_anchor=None,
    verbose: bool = False,
    theta_radius: float | None = None,
):
    n = X.shape[0]
    stats = TimerStats()
    t_total0 = time.perf_counter()

    t0 = time.perf_counter()
    if coreset_kind == "uniform":
        idx, weights = construct_uniform_weighted_coreset(n, coreset_ratio, seed=seed)
        stats.score_time = time.perf_counter() - t0
        stats.construct_time = stats.score_time
    elif coreset_kind == "dualcore_epsilon_layer":
        idx, weights = construct_epsilon_dualcore_layer_coreset(
            X, y, delta=delta, coreset_ratio=coreset_ratio, seed=seed, theta_anchor=theta_anchor
        )
        stats.score_time = time.perf_counter() - t0
        stats.construct_time = stats.score_time
    elif coreset_kind == "dualcore_epsilon_paper":
        idx, weights, diag = construct_epsilon_dualcore_paper_coreset(
            X, y, rho=rho, delta=delta, coreset_ratio=coreset_ratio, seed=seed,
            l2=l2, solver_preference="MOSEK", anchor_solver="cvxpy"
        )
        stats.score_time = float(diag.get("construct_time", time.perf_counter() - t0))
        stats.construct_time = stats.score_time
        stats.anchor_time = float(diag.get("anchor_time", 0.0))
        stats.anchor_solve_time = float(diag.get("anchor_solve_time", 0.0))
        stats.layer_time = float(diag.get("layer_time", 0.0))
        stats.anchor_used_solver = str(diag.get("anchor_used_solver", ""))
    else:
        raise ValueError("Unknown coreset_kind. Use 'uniform', 'dualcore_epsilon_layer', or 'dualcore_epsilon_paper'.")

    beta, bias, solve_time, used_solver, status = _weighted_epsilon_objective_cvxpy(
        X[idx], y[idx], weights,
        rho=rho, delta=delta, l2=l2,
        theta0=theta_anchor,
        solver_preference=solver_preference,
        verbose=verbose,
        theta_radius=theta_radius,
    )
    stats.solve_time = solve_time
    stats.solve_calls = 1
    stats.total_time = time.perf_counter() - t_total0
    stats.used_solver = used_solver
    stats.cvxpy_status = status
    stats.effective_size = int(idx.size)
    stats.effective_ratio = float(idx.size / max(1, n))

    obj_full = robust_linreg_objective(X, y, beta, bias, rho, delta, l2=l2)
    return beta, bias, idx, weights, obj_full, stats


def p2l_vanilla_cvxpy_score(
    X,
    y,
    rho,
    delta,
    tau_score=1.0,
    score_mode: str = "abs_residual",
    add_batch=1024,
    max_add=None,
    stop_quantile=0.995,
    l2=1e-8,
    solver_preference: str = "MOSEK",
    verbose: bool = False,
):
    N, d = X.shape
    if max_add is None:
        max_add = N

    stats = TimerStats()
    t_total0 = time.perf_counter()

    in_T = np.zeros(N, dtype=bool)
    T: list[int] = []

    beta = np.zeros(d, dtype=np.float64)
    bias = 0.0
    theta = pack(beta, bias)

    while True:
        stats.outer_iters += 1
        if len(T) >= max_add:
            break

        t0 = time.perf_counter()
        scores = per_sample_active_scores(X, y, beta, bias, delta, score_mode=score_mode)
        stats.score_time += time.perf_counter() - t0

        rem_scores = scores[~in_T]
        q = float(np.quantile(rem_scores, stop_quantile)) if rem_scores.size else 0.0
        if q <= tau_score:
            break

        t0 = time.perf_counter()
        rem_idx = np.where(~in_T)[0]
        b = min(add_batch, rem_idx.size, max_add - len(T))
        if b <= 0:
            break
        rem_s = scores[rem_idx]
        top_local = np.argpartition(rem_s, -b)[-b:]
        batch = rem_idx[top_local]
        batch = batch[np.argsort(scores[batch])[::-1]]
        stats.select_time += time.perf_counter() - t0

        for j in batch:
            in_T[int(j)] = True
            T.append(int(j))

        T_idx = np.array(T, dtype=int)
        beta, bias, _, solve_time, used_solver, status = solve_full_cvxpy(
            X[T_idx], y[T_idx], rho, delta, l2=l2,
            theta0=theta, solver_preference=solver_preference, verbose=verbose
        )
        theta = pack(beta, bias)
        stats.solve_time += solve_time
        stats.solve_calls += 1
        stats.used_solver = used_solver
        stats.cvxpy_status = status

    T_idx = np.array(T, dtype=int)

    obj_full = robust_linreg_objective(X, y, beta, bias, rho, delta, l2=l2)
    stats.total_time = time.perf_counter() - t_total0
    return beta, bias, T_idx, obj_full, stats


def predicted_loss_perturbation_for_prefix(objective_losses, T_idx, sorted_remaining_idx, b):
    m = int(T_idx.size)
    if b <= 0 or sorted_remaining_idx.size == 0:
        return 0.0
    b = min(b, sorted_remaining_idx.size)
    mean_B = float(np.mean(objective_losses[sorted_remaining_idx[:b]]))
    if m == 0:
        return mean_B
    mean_T = float(np.mean(objective_losses[T_idx]))
    return float((b / (m + b)) * max(0.0, mean_B - mean_T))


def choose_batch_size_trust_region_score(
    scores,
    objective_losses,
    in_T,
    T_idx,
    candidate_batch_sizes,
    batch_cap,
    max_add_remaining,
    alpha,
    max_batch_absolute,
    max_batch_fraction_of_T,
    bootstrap,
    bootstrap_batch,
    pafo_tau_floor=1.0e-12,
):
    rem_idx = np.where(~in_T)[0]
    if rem_idx.size == 0 or max_add_remaining <= 0:
        return 0, 0.0, 0.0, rem_idx

    rem_scores = scores[rem_idx]
    order = np.lexsort((rem_idx, -rem_scores))
    sorted_remaining_idx = rem_idx[order]

    if bootstrap:
        b = min(bootstrap_batch, sorted_remaining_idx.size, max_add_remaining)
        pred = predicted_loss_perturbation_for_prefix(objective_losses, T_idx, sorted_remaining_idx, b)
        return int(b), float(pred), float(pred), sorted_remaining_idx

    m = int(T_idx.size)
    mean_T = float(np.mean(objective_losses[T_idx])) if m > 0 else 0.0

    top_remaining = float(objective_losses[sorted_remaining_idx[0]]) if sorted_remaining_idx.size else 0.0
    target = float(alpha) * max(mean_T, top_remaining, float(pafo_tau_floor))

    cap_by_fraction = max(1, int(np.ceil(max_batch_fraction_of_T * max(1, m))))
    effective_cap = min(
        int(batch_cap),
        int(max_batch_absolute),
        int(cap_by_fraction),
        int(max_add_remaining),
        int(sorted_remaining_idx.size),
    )
    effective_cap = max(1, effective_cap)

    chosen = int(effective_cap)
    chosen_pred = predicted_loss_perturbation_for_prefix(
        objective_losses, T_idx, sorted_remaining_idx, chosen
    )

    for c in range(1, effective_cap + 1):
        pred = predicted_loss_perturbation_for_prefix(objective_losses, T_idx, sorted_remaining_idx, c)
        if pred >= target:
            chosen = c
            chosen_pred = pred
            break

    return int(chosen), float(chosen_pred), float(target), sorted_remaining_idx


def p2l_gradient_trust_region_score(
    X,
    y,
    rho,
    delta,
    tau_score=1.0,
    score_mode: str = "tube_excess",
    stop_quantile=0.995,
    stop_rule: str = "max",
    max_add=None,
    K_inner=25,
    l2=1e-8,
    step_scale=0.8,
    inner_batch_size: Optional[int] = 4096,
    final_polish_steps: int = 1000,
    final_polish_batch: Optional[int] = 4096,
    final_polish_step_scale: float = 0.05,
    final_polish_mode: str = "adam",
    final_lbfgs_maxiter: int = 80,
    final_lbfgs_ftol: float = 1e-9,
    final_lbfgs_gtol: float = 1e-6,
    final_adam_lr: float = 1e-2,
    final_adam_beta1: float = 0.9,
    final_adam_beta2: float = 0.999,
    final_adam_eps: float = 1e-8,
    final_adam_lr_decay: float = 0.0,
    final_polish_early_stop_every: Optional[int] = 25,
    final_polish_early_stop_patience: int = 3,
    final_polish_early_stop_rel_tol: float = 1e-4,


    background_size: int = 0,
    background_batch: Optional[int] = 0,
    mixed_polish_omega: float = 1.0,
    use_background_set: bool = False,
    representative_batch_fraction: float = 0.0,
    warm_start_mode: str = "zero",
    restore_prepolish_if_worse: bool = False,
    prepolish_validation_size: int = 0,
    prepolish_validation_metric: str = "rmse",
    polish_switch_rho: float = 1e-2,
    hybrid_validation_size: int = 0,
    hybrid_validation_metric: str = "epsilon",
    candidate_batch_sizes=(),
    batch_cap_init=512,
    max_batch_absolute=2048,
    max_batch_fraction_of_T=1.0,
    alpha_low_rho=0.10,
    alpha_mid_rho=0.15,
    alpha_high_rho=0.25,
    rho_low_threshold=1e-3,
    rho_mid_threshold=1e-2,
    bootstrap_outer_iters=1,
    bootstrap_batch=512,
    bootstrap_min_T=512,
    monitor_top_q=0,
    trust_eta_low=0.25,
    trust_eta_high=0.75,
    trust_shrink=0.5,
    trust_grow=1.5,
    trust_eps=1e-6,
    ratio_clip=10.0,
    pafo_perturbation_target: Optional[float] = None,
    pafo_tau_floor: float = 1.0e-12,
    pafo_batching: str = "objective_perturbation",
    shock_fraction: float = 0.25,
    adaptive_c_sigma: float = 0.5,
    adaptive_s_min: float = 0.05,
    adaptive_s_max: float = 0.5,
    eta_grow: float = 1.0,
    J_max: Optional[int] = None,
    residual_check_every: int = 1,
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
    theta_radius: float | None = None,
    debug_print=False,
):
    N, d = X.shape
    if max_add is None:
        max_add = N
    max_add = int(min(max_add, N))


    K_inner = int(0 if K_inner is None else K_inner)
    inner_batch_size = None if inner_batch_size is None else int(inner_batch_size)
    final_polish_steps = int(0 if final_polish_steps is None else final_polish_steps)
    final_polish_batch = None if final_polish_batch is None else int(final_polish_batch)
    batch_cap = int(1 if batch_cap_init is None else batch_cap_init)
    max_batch_absolute = int(N if max_batch_absolute is None else max_batch_absolute)
    bootstrap_outer_iters = int(0 if bootstrap_outer_iters is None else bootstrap_outer_iters)
    bootstrap_batch = int(1 if bootstrap_batch is None else bootstrap_batch)
    bootstrap_min_T = int(0 if bootstrap_min_T is None else bootstrap_min_T)
    max_batch_fraction_of_T = float(1.0 if max_batch_fraction_of_T is None else max_batch_fraction_of_T)
    trust_eps = float(1e-12 if trust_eps is None else trust_eps)

    stats = TimerStats()
    t_total0 = time.perf_counter()

    in_T = np.zeros(N, dtype=bool)
    T: list[int] = []


    beta = np.zeros(d, dtype=np.float64)
    bias = 0.0

    rng = np.random.default_rng(0)
    L_est = estimate_lipschitz_for_gradient_step(X, rho, delta, l2)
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
        if str(stop_rule).lower() not in ("max", "p2l", "preferent"):
            raise ValueError("oracle_residual_budget_safe_prefix requires stop_rule='max'.")
        if int(final_polish_steps) != 0:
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

    if rho <= rho_low_threshold:
        alpha = float(alpha_low_rho)
    elif rho <= rho_mid_threshold:
        alpha = float(alpha_mid_rho)
    else:
        alpha = float(alpha_high_rho)

    outer_iter = 0
    R_aug = float(np.max(np.sqrt(np.sum(X * X, axis=1) + 1.0))) if X.size else np.sqrt(2.0)
    G_l = float(R_aug)

    def oracle_quantities(T_idx: np.ndarray):
        loss_grads = per_sample_epsilon_subgradients(X[T_idx], y[T_idx], beta, bias, delta)
        g_T_loss = np.mean(loss_grads, axis=0)
        radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
        shared_beta = float(rho) * beta / radius
        if l2 > 0:
            shared_beta = shared_beta + float(l2) * beta
        g_r = pack(shared_beta, 0.0)
        s_T = g_r + g_T_loss
        p = unconstrained_oracle_residual(s_T)
        H = selected_history_shock_bound(G_l, g_T_loss)
        return loss_grads, g_T_loss, p, H

    def bundle_regularizer(theta_eval: np.ndarray) -> tuple[float, np.ndarray]:
        beta_eval, _ = unpack(theta_eval)
        radius = np.sqrt(float(np.dot(beta_eval, beta_eval)) + 1.0)
        value = float(rho) * radius + 0.5 * float(l2) * float(np.dot(beta_eval, beta_eval))
        grad_beta = float(rho) * beta_eval / radius
        if l2 > 0:
            grad_beta = grad_beta + float(l2) * beta_eval
        return value, pack(grad_beta, 0.0)

    def bundle_mean_loss_components(theta_eval: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
        beta_eval, bias_eval = unpack(theta_eval)
        losses = per_sample_epsilon_losses(X[idx], y[idx], beta_eval, bias_eval, delta)
        loss_grads = per_sample_epsilon_subgradients(X[idx], y[idx], beta_eval, bias_eval, delta)
        return float(np.mean(losses)), np.mean(loss_grads, axis=0)

    def bundle_selected_objective(theta_eval: np.ndarray, idx: np.ndarray) -> SelectedObjectiveEvaluation:
        theta_eval = np.asarray(theta_eval, dtype=np.float64).reshape(-1)
        reg_value, reg_grad = bundle_regularizer(theta_eval)
        mean_loss, mean_loss_grad = bundle_mean_loss_components(theta_eval, idx)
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
        reg_value, reg_grad = bundle_regularizer(theta_eval)
        del reg_value
        mean_loss, mean_loss_grad = bundle_mean_loss_components(theta_eval, idx)
        del mean_loss
        return float(unconstrained_oracle_residual(reg_grad + mean_loss_grad))

    bundle_task = CallbackBundleTask(
        dimension=d + 1,
        evaluate_selected_objective_fn=bundle_selected_objective,
        evaluate_mean_loss_components_fn=bundle_mean_loss_components,
        project_fn=lambda z: project_theta_radius(z, theta_radius),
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

    if use_oracle_safe_prefix:
        if str(oracle_safe_initial_selection_strategy).lower() != "fixed_prefix":
            raise ValueError("oracle_residual_budget_safe_prefix currently requires fixed_prefix initialization.")
        init_size = min(max(1, int(oracle_safe_initial_selected_size)), N, max_add)
        init = np.arange(init_size, dtype=int)
        in_T[init] = True
        T.extend(init.tolist())
        stats.batch_sizes.append(int(init_size))

    def _stable_descending_order(indices: np.ndarray, values: np.ndarray) -> np.ndarray:


        return indices[np.lexsort((indices, -values))]

    def _active_objective_on_indices(idx: np.ndarray, beta_: np.ndarray, bias_: float) -> float:
        if idx.size == 0:
            radius = np.sqrt(float(np.dot(beta_, beta_)) + 1.0)
            return float(rho * radius + 0.5 * l2 * float(np.dot(beta_, beta_)))
        return robust_linreg_objective(X[idx], y[idx], beta_, bias_, rho, delta, l2=l2)

    def _local_cap(rem_count: int, current_T_size: int) -> int:
        if rem_count <= 0 or (max_add - current_T_size) <= 0:
            return 0
        cap_by_fraction = int(np.ceil(max_batch_fraction_of_T * max(1, current_T_size)))
        cap_by_fraction = max(1, cap_by_fraction)
        return int(max(0, min(
            rem_count,
            max_add - current_T_size,
            max_batch_absolute,
            max(1, batch_cap),
            cap_by_fraction,
        )))

    def _choose_selected_prefix(
        rem_idx_sorted: np.ndarray,
        objective_losses: np.ndarray,
        T_idx: np.ndarray,
        bootstrap: bool,
    ):
        rem_count = int(rem_idx_sorted.size)
        if rem_count <= 0:
            return np.array([], dtype=int), 0.0, 0.0

        if bootstrap:
            b = min(int(bootstrap_batch), rem_count, max_add - int(T_idx.size), int(max_batch_absolute))
            if int(T_idx.size) > 0:
                b = min(b, max(1, int(np.ceil(max_batch_fraction_of_T * int(T_idx.size)))))
            b = max(0, int(b))
            if b <= 0:
                return np.array([], dtype=int), 0.0, 0.0
            m = int(T_idx.size)
            mean_T = float(np.mean(objective_losses[T_idx])) if m > 0 else 0.0
            prefix_losses = objective_losses[rem_idx_sorted[:b]]
            mean_B = float(np.mean(prefix_losses))
            pred = float((b / (m + b)) * max(0.0, mean_B - mean_T))
            top_remaining = float(prefix_losses[0]) if prefix_losses.size else 0.0
            target = float(alpha) * max(mean_T, top_remaining, float(pafo_tau_floor))
            batch = rem_idx_sorted[:b].astype(int)
            assert np.array_equal(batch, rem_idx_sorted[:batch.size])
            return batch, pred, target

        feasible_upper = _local_cap(rem_count, int(T_idx.size))
        if feasible_upper <= 0:
            return np.array([], dtype=int), 0.0, 0.0

        m = int(T_idx.size)
        mean_T = float(np.mean(objective_losses[T_idx])) if m > 0 else 0.0
        prefix_losses = objective_losses[rem_idx_sorted[:feasible_upper]]
        prefix_cumsum = np.cumsum(prefix_losses)
        top_remaining = float(prefix_losses[0]) if prefix_losses.size else 0.0
        target = float(alpha) * max(mean_T, top_remaining, float(pafo_tau_floor))

        chosen_b = feasible_upper
        chosen_delta = 0.0

        for b in range(1, feasible_upper + 1):
            mean_B = float(prefix_cumsum[b - 1] / float(b))
            delta_b = float((b / (m + b)) * max(0.0, mean_B - mean_T))
            chosen_delta = delta_b
            if delta_b >= target:
                chosen_b = b
                break

        batch = rem_idx_sorted[:chosen_b].astype(int)
        assert np.array_equal(batch, rem_idx_sorted[:batch.size])
        return batch, float(chosen_delta), float(target)

    while True:
        stats.outer_iters += 1
        if len(T) >= max_add:
            termination_reason = "max_add_reached_with_violators" if use_oracle_safe_prefix else "max_add_reached"
            break

        current_shock_fraction = float(shock_fraction)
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
                gb, gbias = robust_linreg_grad(X[T_gate], y[T_gate], beta, bias, rho, delta, l2=l2)
                residual = float(np.linalg.norm(pack(gb, gbias)))
                residual_pre = float(residual)
                if use_adaptive_shock:
                    current_shock_fraction = adaptive_shock_fraction(residual, G_l, adaptive_c_sigma, adaptive_s_min, adaptive_s_max)
                sigma_k = float(current_shock_fraction) * G_l
                target_residual_band = float(residual_budget_target_fraction) * G_l if use_residual_budget else float("nan")
                min_shock_budget = float(residual_budget_min_shock_fraction) * G_l if use_residual_budget else 0.0
                gate_threshold = max(0.0, target_residual_band - min_shock_budget) if use_residual_budget else float(eta_grow) * sigma_k
            max_steps = int(bundle_config.max_bundle_iterations) if (use_proximal_bundle and use_oracle_safe_prefix) else int(K_inner if J_max is None else J_max)
            steps_done = 0
            if use_proximal_bundle and use_oracle_safe_prefix:
                theta0 = pack(beta, bias)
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
                beta, bias = unpack(project_theta_radius(correction.theta, theta_radius))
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
                t_gate = time.perf_counter()
                while steps_done <= max_steps:
                    if use_oracle_safe_prefix:
                        loss_grads_T, g_T_loss, residual, H_k = oracle_quantities(T_gate)
                        correction_epsilon = correction_target(T_gate.size)
                        gate_threshold = correction_epsilon
                    else:
                        gb, gbias = robust_linreg_grad(X[T_gate], y[T_gate], beta, bias, rho, delta, l2=l2)
                        residual = float(np.linalg.norm(pack(gb, gbias)))
                    if (residual <= correction_epsilon if use_oracle_safe_prefix else residual <= gate_threshold):
                        break
                    if steps_done >= max_steps:
                        break
                    take = min(check_every, max_steps - steps_done)
                    beta, bias = gradient_steps_on_T(
                        X, y,
                        T_idx=T_gate,
                        beta=beta,
                        bias=bias,
                        rho=rho,
                        delta=delta,
                        steps=take,
                        l2=l2,
                        step_scale=step_scale,
                        inner_batch_size=inner_batch_size,
                        rng=rng,
                        L_est=L_est,
                    )
                    beta, bias = unpack(project_theta_radius(pack(beta, bias), theta_radius))
                    steps_done += int(take)
                stats.solve_time += time.perf_counter() - t_gate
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

        t0 = time.perf_counter()
        scores = per_sample_active_scores(X, y, beta, bias, delta, score_mode=score_mode)
        objective_losses = per_sample_epsilon_losses(X, y, beta, bias, delta)
        stats.score_time += time.perf_counter() - t0

        rem_idx = np.where(~in_T)[0]
        if rem_idx.size == 0:
            break

        stop_values = objective_losses if use_oracle_safe_prefix else scores
        rem_scores = stop_values[rem_idx]
        if str(stop_rule).lower() in ("max", "p2l", "preferent"):
            stop_score = float(np.max(rem_scores)) if rem_scores.size else 0.0
        else:


            stop_score = float(np.quantile(rem_scores, stop_quantile)) if rem_scores.size else 0.0
        if stop_score <= tau_score:
            termination_reason = "p2l_stop_satisfied"
            p2l_stop_satisfied = True
            certified_run = bool(use_oracle_safe_prefix)
            break

        T_idx_old = np.array(T, dtype=int)
        bootstrap = (len(T) == 0) if use_oracle_safe_prefix else ((outer_iter < bootstrap_outer_iters) or (len(T) < bootstrap_min_T))

        t0 = time.perf_counter()
        rank_values = objective_losses if use_oracle_safe_prefix else scores
        if use_oracle_safe_prefix:
            rem_idx = rem_idx[objective_losses[rem_idx] > float(tau_score)]
        rem_idx_sorted = _stable_descending_order(rem_idx, rank_values[rem_idx])
        if use_gradient_shock and not bootstrap:
            if use_oracle_safe_prefix:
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
                b = min(int(cap_theory), int(max_add - len(T)))
                if residual_budget_max_batch_absolute is not None:
                    b = min(b, int(residual_budget_max_batch_absolute))
            elif use_residual_budget:
                if not gate_satisfied and not bool(residual_budget_allow_uncertified_growth):
                    cap_theory = 0
                    b = 0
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
                    b = apply_engineering_batch_caps(
                        cap_theory,
                        len(T),
                        int(rem_idx_sorted.size),
                        int(max_add - len(T)),
                        cap_absolute,
                        cap_fraction,
                    )
                    if b <= 0 and bool(residual_budget_allow_uncertified_growth) and rem_idx_sorted.size > 0:
                        b = min(int(residual_budget_min_batch_if_certified), int(rem_idx_sorted.size), int(max_add - len(T)))
            else:
                cap_theory = shock_batch_cap(
                    len(T),
                    int(rem_idx_sorted.size),
                    current_shock_fraction,
                    None if use_adaptive_shock else int(max_batch_absolute),
                    None if use_adaptive_shock else float(max_batch_fraction_of_T),
                )
                b = min(int(cap_theory), int(max_add - len(T)))
            if b > 0:
                batch = rem_idx_sorted[:b].astype(int)
                losses_T = objective_losses[T_idx_old] if T_idx_old.size else np.array([], dtype=np.float64)
                prefix_losses = objective_losses[batch]
                mean_T = float(np.mean(losses_T)) if losses_T.size else 0.0
                pred_delta = float((b / float(len(T) + b)) * max(0.0, float(np.mean(prefix_losses)) - mean_T))
                target = float(current_shock_fraction) * G_l
                shock_fractions.append(float(current_shock_fraction))
                worst_shock_hat = selected_history_worst_case_shock(len(T), b, H_k) if use_oracle_safe_prefix else worst_case_stationarity_shock(len(T), b, G_l)
                shock_hat = stationarity_shock(
                    per_sample_epsilon_subgradients(X[T_idx_old], y[T_idx_old], beta, bias, delta),
                    per_sample_epsilon_subgradients(X[batch], y[batch], beta, bias, delta),
                )
                if use_oracle_safe_prefix:
                    T_union_diag = np.concatenate([T_idx_old, batch.astype(int)])
                    _, _, next_residual, _ = oracle_quantities(T_union_diag)
                shock_values.append(shock_hat)
            else:
                batch = np.array([], dtype=int)
                pred_delta = 0.0
                target = 0.0
                shock_hat = 0.0
        else:
            batch, pred_delta, target = _choose_selected_prefix(
                rem_idx_sorted=rem_idx_sorted,
                objective_losses=objective_losses,
                T_idx=T_idx_old,
                bootstrap=bootstrap,
            )
        stats.select_time += time.perf_counter() - t0

        if batch.size == 0:
            if use_oracle_safe_prefix:
                termination_reason = "optimization_failure_no_certified_growth"
                certified_run = False
            break


        for j in batch:
            in_T[int(j)] = True
            T.append(int(j))

        T_idx_new = np.array(T, dtype=int)
        if (use_adaptive_shock or use_residual_budget or use_oracle_safe_prefix) and not bootstrap:
            adaptive_trace.append({
                "outer_iter": int(stats.outer_iters),
                "active_size_before": int(T_idx_old.size),
                "active_size_after": int(T_idx_new.size),
                "batch_size": int(batch.size),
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
                "safe_cap_after_resource_limits": int(b) if use_oracle_safe_prefix else -1,
                "batch_cap_theory": int(cap_theory),
                "batch_cap_engineering": int(b),
                "batch_size_actual": int(batch.size),
                "B_cap": int(batch.size),
                "inner_steps": int(steps_done),
                "J_max_hit": bool(steps_done >= max_steps),
                "gate_satisfied": bool(gate_satisfied),
                "gate_failure": bool(not gate_satisfied),
                "delta_value": float(pred_delta),
                "objective_perturbation": float(pred_delta),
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
                "max_score_before_growth": float(stop_score),
                "tau_stop": float(tau_score),
                "growth_certified": bool(gate_satisfied and worst_shock_hat <= sigma_k + 1e-12),
                "termination_reason": "",
                "p2l_stop_satisfied": False,
                "certified_run": bool(use_oracle_safe_prefix),
                "status": "grew",
            })

        beta_before = beta.copy()
        bias_before = float(bias)
        obj_before_on_new_T = _active_objective_on_indices(T_idx_new, beta_before, bias_before)


        if not use_gradient_shock:
            t0 = time.perf_counter()
            beta, bias = gradient_steps_on_T(
                X, y,
                T_idx=T_idx_new,
                beta=beta,
                bias=bias,
                rho=rho,
                delta=delta,
                steps=K_inner,
                l2=l2,
                step_scale=step_scale,
                inner_batch_size=inner_batch_size,
                rng=rng,
                L_est=L_est,
            )
            beta, bias = unpack(project_theta_radius(pack(beta, bias), theta_radius))
            stats.solve_time += time.perf_counter() - t0
            stats.solve_calls += 1

        obj_after_on_new_T = _active_objective_on_indices(T_idx_new, beta, bias)
        actual_progress = max(0.0, obj_before_on_new_T - obj_after_on_new_T)
        ratio = actual_progress / max(float(pred_delta), trust_eps)
        ratio = float(np.clip(ratio, -float(ratio_clip), float(ratio_clip)))

        stats.batch_sizes.append(int(batch.size))
        stats.trust_ratios.append(float(ratio))

        if not bootstrap and not use_gradient_shock:
            if ratio < trust_eta_low:
                batch_cap = max(1, int(np.floor(float(trust_shrink) * batch_cap)))
                stats.trust_shrinks += 1
            elif ratio > trust_eta_high:
                batch_cap = min(max_batch_absolute, int(np.ceil(float(trust_grow) * batch_cap)))
                stats.trust_grows += 1

        if debug_print:
            print(
                f"[PAFO-preferent-eps] iter={outer_iter:03d} |T|={len(T):5d} "
                f"b={int(batch.size):4d} cap={batch_cap:4d} pred={pred_delta:.3e} "
                f"target={target:.3e} actual={actual_progress:.3e} ratio={ratio:.3f} "
                f"bootstrap={bootstrap}"
            )

        outer_iter += 1


    T_idx = np.array(T, dtype=int)
    polish_time = 0.0
    if final_polish_mode is not None and str(final_polish_mode).lower() != "none" and T_idx.size > 0 and final_polish_steps > 0:
        t_polish0 = time.perf_counter()
        mode = str(final_polish_mode).lower()

        if mode in ("adam", "t_only_adam", "mixed_adam"):
            beta, bias = polish_T_only_adam(
                X, y,
                T_idx=T_idx,
                beta=beta,
                bias=bias,
                rho=rho,
                delta=delta,
                steps=int(final_polish_steps),
                l2=l2,
                batch_size=final_polish_batch,
                lr=float(final_adam_lr),
                beta1=float(final_adam_beta1),
                beta2=float(final_adam_beta2),
                eps=float(final_adam_eps),
                lr_decay=float(final_adam_lr_decay),
                early_stop_every=None,
                early_stop_patience=0,
                early_stop_rel_tol=float(final_polish_early_stop_rel_tol),
                rng=rng,
            )
            stats.selected_polish_mode = "adam_T_only"
        elif mode in ("minibatch_decay", "full_gd", "minibatch_gd"):
            beta, bias = polish_T_only_minibatch_decayed(
                X, y,
                T_idx=T_idx,
                beta=beta,
                bias=bias,
                rho=rho,
                delta=delta,
                steps=int(final_polish_steps),
                l2=l2,
                batch_size=final_polish_batch,
                eta0=float(final_polish_step_scale),
                rng=rng,
            )
            stats.selected_polish_mode = "minibatch_decay_T_only"
        elif mode in ("lbfgs", "mixed_lbfgs"):
            beta, bias, _, lbfgs_res = solve_full_lbfgs(
                X[T_idx], y[T_idx],
                rho=rho,
                delta=delta,
                l2=l2,
                theta0=pack(beta, bias),
                maxiter=int(final_lbfgs_maxiter),
            )
            stats.selected_polish_mode = "lbfgs_T_only"
            stats.lbfgs_nit = int(getattr(lbfgs_res, "nit", 0)) if lbfgs_res is not None else 0
            stats.lbfgs_nfev = int(getattr(lbfgs_res, "nfev", 0)) if lbfgs_res is not None else 0
        else:

            beta, bias = polish_T_only_adam(
                X, y,
                T_idx=T_idx,
                beta=beta,
                bias=bias,
                rho=rho,
                delta=delta,
                steps=int(final_polish_steps),
                l2=l2,
                batch_size=final_polish_batch,
                lr=float(final_adam_lr),
                beta1=float(final_adam_beta1),
                beta2=float(final_adam_beta2),
                eps=float(final_adam_eps),
                lr_decay=float(final_adam_lr_decay),
                rng=rng,
            )
            stats.selected_polish_mode = "adam_T_only_fallback"

        beta, bias = unpack(project_theta_radius(pack(beta, bias), theta_radius))
        polish_time = time.perf_counter() - t_polish0
        stats.polish_time = float(polish_time)
        stats.solve_time += float(polish_time)

    obj_full = robust_linreg_objective(X, y, beta, bias, rho, delta, l2=l2)

    stats.background_size = 0
    stats.background_overlap = 0
    stats.background_only_size = 0
    stats.effective_size = int(T_idx.size)
    stats.effective_ratio = float(T_idx.size / max(1, N))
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
    stats.final_polish_mode = str(final_polish_mode)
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
    return beta, bias, T_idx, float(obj_full), stats


def pafo_select_cvxpy_polish_baseline(
    X,
    y,
    T,
    beta_warm,
    bias_warm,
    rho,
    delta,
    l2=1e-8,
    background_size: int = 4096,
    add_background_to_support: bool = False,
    seed: int = 0,
    solver_preference: str = "MOSEK",
    base_stats: Optional[TimerStats] = None,
):
    stats = TimerStats()
    N = X.shape[0]
    T_idx = np.asarray(T, dtype=int)
    rng = np.random.default_rng(seed)

    if add_background_to_support and background_size is not None and int(background_size) > 0:
        bg_size = min(int(background_size), N)
        background_idx = rng.choice(N, size=bg_size, replace=False).astype(int)
        C = np.union1d(T_idx, background_idx).astype(int)
    else:
        background_idx = np.array([], dtype=int)
        C = T_idx.astype(int)
    if C.size == 0:
        C = np.arange(N, dtype=int)
    weights = np.ones(C.size, dtype=np.float64) / max(1, C.size)


    if base_stats is not None:
        active_time = max(0.0, float(getattr(base_stats, "total_time", 0.0)) - float(getattr(base_stats, "polish_time", 0.0)))
    else:
        active_time = 0.0

    beta_c, bias_c, cvx_solve_time, used_solver, status = _weighted_epsilon_objective_cvxpy(
        X[C], y[C], weights,
        rho=rho, delta=delta, l2=l2,
        theta0=pack(beta_warm, bias_warm),
        solver_preference=solver_preference,
    )
    obj = robust_linreg_objective(X, y, beta_c, bias_c, rho, delta, l2=l2)

    stats.score_time = active_time
    stats.solve_time = cvx_solve_time
    stats.polish_time = cvx_solve_time
    stats.total_time = active_time + cvx_solve_time
    stats.solve_calls = 1
    stats.used_solver = used_solver
    stats.cvxpy_status = status
    stats.background_size = int(background_idx.size)
    stats.background_overlap = int(T_idx.size + background_idx.size - C.size)
    stats.background_only_size = int(C.size - T_idx.size)
    stats.effective_size = int(C.size)
    stats.effective_ratio = float(C.size / max(1, N))
    stats.selected_polish_mode = "cvxpy_on_T" if not add_background_to_support else "cvxpy_on_T_union_U"

    return beta_c, bias_c, C, weights, obj, stats


def evaluate_regression(X_train, y_train, X_test, y_test, beta, bias, y_scaler, delta: float = 0.5):
    pred_train = predict(X_train, beta, bias)
    pred_test = predict(X_test, beta, bias)

    resid_train = pred_train - y_train
    resid_test = pred_test - y_test

    rmse_train_std = float(np.sqrt(mean_squared_error(y_train, pred_train)))
    rmse_test_std = float(np.sqrt(mean_squared_error(y_test, pred_test)))
    mae_train_std = float(mean_absolute_error(y_train, pred_train))
    mae_test_std = float(mean_absolute_error(y_test, pred_test))
    r2 = float(r2_score(y_test, pred_test))

    tube_violation_frac_train = float(np.mean(np.abs(resid_train) > float(delta)))
    tube_violation_frac_test = float(np.mean(np.abs(resid_test) > float(delta)))

    y_std = float(y_scaler.scale_[0])
    return {
        "rmse_train_std": rmse_train_std,
        "rmse_test_std": rmse_test_std,
        "mae_train_std": mae_train_std,
        "mae_test_std": mae_test_std,
        "rmse_test_orig": rmse_test_std * y_std,
        "mae_test_orig": mae_test_std * y_std,
        "r2_test": r2,
        "tube_violation_frac_train": tube_violation_frac_train,
        "tube_violation_frac_test": tube_violation_frac_test,

        "tail_frac_train": tube_violation_frac_train,
        "tail_frac_test": tube_violation_frac_test,
    }


def pafo_quality_config_grid():
    return [
        dict(name="PAFO-Q-adam-w045-bg4096", final_polish_mode="mixed_adam", mixed_polish_omega=0.45, background_size=4096, final_polish_steps=1200, final_lbfgs_maxiter=50),
        dict(name="PAFO-Q-adam-w060-bg4096", final_polish_mode="mixed_adam", mixed_polish_omega=0.60, background_size=4096, final_polish_steps=1200, final_lbfgs_maxiter=50),
        dict(name="PAFO-Q-auto-w045-bg4096", final_polish_mode="mixed_auto", mixed_polish_omega=0.45, background_size=4096, final_polish_steps=1000, final_lbfgs_maxiter=50),
        dict(name="PAFO-Q-auto-w060-bg4096", final_polish_mode="mixed_auto", mixed_polish_omega=0.60, background_size=4096, final_polish_steps=1000, final_lbfgs_maxiter=50),
        dict(name="PAFO-Q-auto-w045-bg8192", final_polish_mode="mixed_auto", mixed_polish_omega=0.45, background_size=8192, final_polish_steps=1000, final_lbfgs_maxiter=50),
    ]


def run_pafo_quality_grid_at_rho(
    X_train,
    y_train,
    X_test,
    y_test,
    y_scaler,
    rho,
    delta,
    l2,
    tau_score,
    score_mode,
    stop_quantile,
    max_add,
):
    print(f"\n========== PAFO quality grid: rho = {rho:.6g} ==========")
    for cfg in pafo_quality_config_grid():
        beta, bias, T, obj, st = p2l_gradient_trust_region_score(
            X_train, y_train,
            rho=rho, delta=delta,
            tau_score=tau_score,
            score_mode=score_mode,
            stop_quantile=stop_quantile,
            max_add=max_add,
            K_inner=30,
            l2=l2,
            step_scale=0.8,
            inner_batch_size=4096,
            final_polish_mode=cfg["final_polish_mode"],
            polish_switch_rho=1e-2,
            hybrid_validation_size=2048,
            hybrid_validation_metric="epsilon",
            final_polish_steps=cfg["final_polish_steps"],
            final_polish_batch=2048,
            final_adam_lr=0.005,
            final_adam_lr_decay=0.0,
            final_polish_early_stop_every=25,
            final_polish_early_stop_patience=3,
            final_polish_early_stop_rel_tol=1e-4,
            final_lbfgs_maxiter=cfg["final_lbfgs_maxiter"],
            final_lbfgs_ftol=1e-9,
            final_lbfgs_gtol=1e-6,
            background_size=cfg["background_size"],
            background_batch=min(4096, cfg["background_size"]),
            mixed_polish_omega=cfg["mixed_polish_omega"],
            candidate_batch_sizes=(256, 512, 1024, 2048),
            batch_cap_init=512,
            max_batch_absolute=2048,
            max_batch_fraction_of_T=1.0,
            alpha_low_rho=0.10,
            alpha_mid_rho=0.15,
            alpha_high_rho=0.25,
            bootstrap_outer_iters=1,
            bootstrap_batch=512,
            bootstrap_min_T=512,
            monitor_top_q=512,
            trust_eta_low=0.25,
            trust_eta_high=0.75,
            trust_shrink=0.5,
            trust_grow=1.5,
            debug_print=False,
        )
        ev = evaluate_regression(X_train, y_train, X_test, y_test, beta, bias, y_scaler, delta=delta)
        print(
            f"[{cfg['name']}] obj={obj:.6e} |T|={len(T):5d} "
            f"eff={getattr(st, 'effective_ratio', len(T)/X_train.shape[0]):.3f} "
            f"RMSE={ev['rmse_test_orig']:.3f}K R2={ev['r2_test']:.4f} tube={ev['tube_violation_frac_test']:.3f} "
            f"time={st.total_time:.3f}s selected={getattr(st, 'selected_polish_mode', cfg['final_polish_mode'])}"
        )


def main():
    X_train, X_test, y_train, y_test, y_train_raw, y_test_raw, y_scaler = load_uci_superconductivity(
        random_state=0, test_size=0.2, max_samples=None
    )


    delta = 0.5


    attack_mode = "gaussian_tube_boundary_target"
    attack_seed = 123
    gaussian_feature_std = 0.25
    random_target_fraction = 0.10
    random_target_std = 2.0
    tube_boundary_fraction = 0.10
    tube_attack_strength = None
    leverage_fraction = 0.10
    leverage_target_strength = 2.0
    outlier_fraction = 0.05
    outlier_x_scale = 3.0
    outlier_y_scale = 5.0

    X_train_clean = X_train.copy()
    y_train_clean = y_train.copy()
    X_train, y_train, attack_info = apply_eps_regression_training_attack(
        X_train, y_train, epsilon=delta,
        attack_mode=attack_mode,
        gaussian_feature_std=gaussian_feature_std,
        random_target_fraction=random_target_fraction,
        random_target_std=random_target_std,
        tube_boundary_fraction=tube_boundary_fraction,
        tube_attack_strength=tube_attack_strength,
        leverage_fraction=leverage_fraction,
        leverage_target_strength=leverage_target_strength,
        outlier_fraction=outlier_fraction,
        outlier_x_scale=outlier_x_scale,
        outlier_y_scale=outlier_y_scale,
        seed=attack_seed,
    )

    N_train, d = X_train.shape
    print("\n===== DRO Linear Regression / UCI Superconductivity =====")
    print(f"Clean train size={X_train_clean.shape[0]}, attacked train size={N_train}, Test size={X_test.shape[0]}, d={d}")
    print("Target is standardized during training; RMSE/MAE are also reported in original K units.")
    print("tube_violation_frac is measured in standardized target units: mean(|residual| > epsilon).")
    print("Active-set criterion: residual appropriateness score, default |r_i| in standardized target units.")
    print("Evaluation protocol: attacked/corrupted training set -> clean held-out test set.")
    print(
        f"Training attack={attack_info['attack_mode']}; Gaussian feature std={attack_info['gaussian_feature_std']}; "
        f"tube boundary corruptions={attack_info['num_tube_boundary_corruptions']} "
        f"(strength={attack_info['tube_attack_strength']}); random target corruptions={attack_info['num_random_target_corruptions']}; "
        f"leverage corruptions={attack_info['num_leverage_corruptions']}; outliers={attack_info['num_outliers']}; seed={attack_info['seed']}"
    )
    if attack_info.get("reference_clean_rmse_std", 0.0) > 0.0:
        print(
            f"Attack reference clean least-squares: RMSE_std={attack_info['reference_clean_rmse_std']:.4f}, "
            f"tube_violation={attack_info['reference_clean_tube_violation']:.3f}"
        )

    l2 = 1e-8
    solver_pref = "MOSEK"
    print(f"CVXPy solver preference={solver_pref} (fallback handled automatically).")
    rho_values = np.logspace(-4, -1, 7)
    score_mode = "tube_excess"
    tau_score = 1e-4
    stop_quantile = 0.995
    max_add = N_train


    coreset_ratio = 0.15
    coreset_seed = 0


    run_solver_free_coreset_adam = True
    coreset_adam_steps = 2000
    coreset_adam_batch_size = None
    coreset_adam_lr = 5e-3
    coreset_adam_lr_decay = 0.0


    make_plots = True
    show_plots = False
    plot_output_dir = "dro_eps_reg_metric_plots"


    run_pareto_sweep = True
    pareto_rho_values = [float(rho_values[3]), float(rho_values[4])]
    pareto_coreset_ratio_grid = [0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60]
    pareto_output_dir = "dro_eps_reg_pareto_plots"


    run_pafo_select_cvxpy_polish = True
    pafo_select_cvxpy_background_size = 4096


    run_pafo_quality_grid = False
    pafo_quality_grid_rhos = [float(rho_values[4])]

    print(f"rho grid={rho_values}")
    print(f"epsilon={delta}, score_mode={score_mode}, tau_score={tau_score}, stop_quantile={stop_quantile}")
    print(f"Coreset baselines: ratio={coreset_ratio:.3f}, solver={solver_pref}; DUALCORE-eps includes uniform-anchor solve + epsilon-loss layer sampling")
    if run_solver_free_coreset_adam:
        print(
            f"Adam downstream coreset baselines: Adam steps={coreset_adam_steps}, "
            f"batch={coreset_adam_batch_size or 'full'}, lr={coreset_adam_lr}"
        )

    methods = [
        "Full-CVXPy",
        "UNISAMP+CVXPy",
        "DUALCORE-eps+CVXPy",
        "UNISAMP+Adam",
        "DUALCORE-eps+Adam",
        "P2L+CVXPy-Eps",
        "P2L+Grad+TR-Uniform+BgHybrid-Eps",
        "PAFO-select+CVXPy-polish",
    ]
    results = {}

    for rho in rho_values:
        rho = float(rho)
        print(f"\n================ rho = {rho:.6g} ================")

        beta1, bias1, obj1, st1 = full_robust_regression_cvxpy(X_train, y_train, rho, delta, l2=l2, solver_preference=solver_pref)
        ev1 = evaluate_regression(X_train, y_train, X_test, y_test, beta1, bias1, y_scaler, delta=delta)
        _append_result(results, "Full-CVXPy", rho, obj1, beta1, bias1, ev1, st1, N_train, T=np.arange(N_train))
        print(
            f"[Full-CVXPy] obj={obj1:.6e} ||beta||={np.linalg.norm(beta1):.3e} "
            f"RMSE={ev1['rmse_test_orig']:.3f}K R2={ev1['r2_test']:.4f} tube={ev1['tube_violation_frac_test']:.3f} "
            f"time={st1.total_time:.3f}s (solve={st1.solve_time:.3f}s, solver={getattr(st1, 'used_solver', '?')})"
        )


        beta_u, bias_u, Cu, wu, obj_u, stu = weighted_coreset_cvxpy_baseline(
            X_train, y_train,
            rho=rho, delta=delta,
            coreset_ratio=coreset_ratio,
            coreset_kind="uniform",
            seed=coreset_seed,
            l2=l2,
            solver_preference=solver_pref,
            theta_anchor=None,
        )
        evu = evaluate_regression(X_train, y_train, X_test, y_test, beta_u, bias_u, y_scaler, delta=delta)
        _append_result(results, "UNISAMP+CVXPy", rho, obj_u, beta_u, bias_u, evu, stu, N_train, T=Cu)
        print(
            f"[UNISAMP+CVXPy] obj={obj_u:.6e} |C|={len(Cu):5d} ({len(Cu)/N_train:.3f}) "
            f"||beta||={np.linalg.norm(beta_u):.3e} "
            f"RMSE={evu['rmse_test_orig']:.3f}K R2={evu['r2_test']:.4f} tube={evu['tube_violation_frac_test']:.3f} "
            f"time={stu.total_time:.3f}s (construct={stu.score_time:.3f}s, "
            f"solve={stu.solve_time:.3f}s, solver={getattr(stu, 'used_solver', '?')})"
        )

        beta_c, bias_c, Cc, wc, obj_c, stc = weighted_coreset_cvxpy_baseline(
            X_train, y_train,
            rho=rho, delta=delta,
            coreset_ratio=coreset_ratio,
            coreset_kind="dualcore_epsilon_paper",
            seed=coreset_seed,
            l2=l2,
            solver_preference=solver_pref,
            theta_anchor=None,
        )
        evc = evaluate_regression(X_train, y_train, X_test, y_test, beta_c, bias_c, y_scaler, delta=delta)
        _append_result(results, "DUALCORE-eps+CVXPy", rho, obj_c, beta_c, bias_c, evc, stc, N_train, T=Cc)
        print(
            f"[DUALCORE-eps+CVXPy] obj={obj_c:.6e} |C|={len(Cc):5d} ({len(Cc)/N_train:.3f}) "
            f"||beta||={np.linalg.norm(beta_c):.3e} "
            f"RMSE={evc['rmse_test_orig']:.3f}K R2={evc['r2_test']:.4f} tube={evc['tube_violation_frac_test']:.3f} "
            f"time={stc.total_time:.3f}s (construct={stc.score_time:.3f}s, "
            f"anchor={getattr(stc, 'anchor_time', 0.0):.3f}s, layer={getattr(stc, 'layer_time', 0.0):.3f}s, "
            f"solve={stc.solve_time:.3f}s, solver={getattr(stc, 'used_solver', '?')})"
        )

        if run_solver_free_coreset_adam:
            beta_ua, bias_ua, Cua, wua, obj_ua, stua = weighted_coreset_adam_baseline(
                X_train, y_train,
                rho=rho, delta=delta,
                coreset_ratio=coreset_ratio,
                coreset_kind="uniform",
                seed=coreset_seed,
                l2=l2,
                theta_anchor=None,
                adam_steps=coreset_adam_steps,
                adam_batch_size=coreset_adam_batch_size,
                adam_lr=coreset_adam_lr,
                adam_lr_decay=coreset_adam_lr_decay,
            )
            evua = evaluate_regression(X_train, y_train, X_test, y_test, beta_ua, bias_ua, y_scaler, delta=delta)
            _append_result(results, "UNISAMP+Adam", rho, obj_ua, beta_ua, bias_ua, evua, stua, N_train, T=Cua)
            print(
                f"[UNISAMP+Adam] obj={obj_ua:.6e} |C|={len(Cua):5d} ({len(Cua)/N_train:.3f}) "
                f"||beta||={np.linalg.norm(beta_ua):.3e} "
                f"RMSE={evua['rmse_test_orig']:.3f}K R2={evua['r2_test']:.4f} tube={evua['tube_violation_frac_test']:.3f} "
                f"time={stua.total_time:.3f}s (construct={stua.score_time:.3f}s, "
                f"solve={stua.solve_time:.3f}s, solver={getattr(stua, 'used_solver', '?')}, "
                f"steps={getattr(stua, 'adam_steps', 0)})"
            )

            beta_ca, bias_ca, Cca, wca, obj_ca, stca = weighted_coreset_adam_baseline(
                X_train, y_train,
                rho=rho, delta=delta,
                coreset_ratio=coreset_ratio,
                coreset_kind="dualcore_epsilon_paper",
                seed=coreset_seed,
                l2=l2,
                theta_anchor=None,
                adam_steps=coreset_adam_steps,
                adam_batch_size=coreset_adam_batch_size,
                adam_lr=coreset_adam_lr,
                adam_lr_decay=coreset_adam_lr_decay,
            )
            evca = evaluate_regression(X_train, y_train, X_test, y_test, beta_ca, bias_ca, y_scaler, delta=delta)
            _append_result(results, "DUALCORE-eps+Adam", rho, obj_ca, beta_ca, bias_ca, evca, stca, N_train, T=Cca)
            print(
                f"[DUALCORE-eps+Adam] obj={obj_ca:.6e} |C|={len(Cca):5d} ({len(Cca)/N_train:.3f}) "
                f"||beta||={np.linalg.norm(beta_ca):.3e} "
                f"RMSE={evca['rmse_test_orig']:.3f}K R2={evca['r2_test']:.4f} tube={evca['tube_violation_frac_test']:.3f} "
                f"time={stca.total_time:.3f}s (construct={stca.score_time:.3f}s, "
                f"anchor={getattr(stca, 'anchor_time', 0.0):.3f}s, layer={getattr(stca, 'layer_time', 0.0):.3f}s, "
                f"solve={stca.solve_time:.3f}s, solver={getattr(stca, 'used_solver', '?')}, "
                f"steps={getattr(stca, 'adam_steps', 0)})"
            )

        beta2, bias2, T2, obj2, st2 = p2l_vanilla_cvxpy_score(
            X_train, y_train,
            rho=rho, delta=delta,
            tau_score=tau_score,
            score_mode=score_mode,
            add_batch=1024,
            max_add=max_add,
            stop_quantile=stop_quantile,
            l2=l2,
            solver_preference=solver_pref,
        )
        ev2 = evaluate_regression(X_train, y_train, X_test, y_test, beta2, bias2, y_scaler, delta=delta)
        _append_result(results, "P2L+CVXPy-Eps", rho, obj2, beta2, bias2, ev2, st2, N_train, T=T2)
        print(
            f"[P2L+CVXPy-Eps] obj={obj2:.6e} |T|={len(T2):5d} ({len(T2)/N_train:.3f}) "
            f"||beta||={np.linalg.norm(beta2):.3e} "
            f"RMSE={ev2['rmse_test_orig']:.3f}K R2={ev2['r2_test']:.4f} tube={ev2['tube_violation_frac_test']:.3f} "
            f"time={st2.total_time:.3f}s (iters={st2.outer_iters}, solve={st2.solve_time:.3f}s, solver={getattr(st2, 'used_solver', '?')})"
        )

        beta3, bias3, T3, obj3, st3 = p2l_gradient_trust_region_score(
            X_train, y_train,
            rho=rho, delta=delta,
            tau_score=tau_score,
            score_mode=score_mode,
            stop_quantile=stop_quantile,
            max_add=max_add,
            K_inner=50,
            l2=l2,
            step_scale=0.8,
            inner_batch_size=4096,
            final_polish_steps=1000,
            final_polish_batch=2048,
            final_polish_step_scale=0.05,
            final_polish_mode="rho_switch",
            polish_switch_rho=1e-2,
            hybrid_validation_size=2048,
            hybrid_validation_metric="epsilon",
            final_lbfgs_maxiter=50,
            final_lbfgs_ftol=1e-9,
            final_lbfgs_gtol=1e-6,
            final_adam_lr=0.005,
            final_adam_lr_decay=0.0,
            final_polish_early_stop_every=25,
            final_polish_early_stop_patience=3,
            final_polish_early_stop_rel_tol=1e-4,
            background_size=4096,
            background_batch=2048,
            mixed_polish_omega=0.6,
            candidate_batch_sizes=(256, 512, 1024, 2048),
            batch_cap_init=512,
            max_batch_absolute=2048,
            max_batch_fraction_of_T=1.0,
            alpha_low_rho=0.10,
            alpha_mid_rho=0.15,
            alpha_high_rho=0.25,
            bootstrap_outer_iters=1,
            bootstrap_batch=512,
            bootstrap_min_T=512,
            monitor_top_q=512,
            trust_eta_low=0.25,
            trust_eta_high=0.75,
            trust_shrink=0.5,
            trust_grow=1.5,
            debug_print=False,
        )
        ev3 = evaluate_regression(X_train, y_train, X_test, y_test, beta3, bias3, y_scaler, delta=delta)
        _append_result(results, "P2L+Grad+TR-Uniform+BgHybrid-Eps", rho, obj3, beta3, bias3, ev3, st3, N_train, T=T3)
        avg_b = float(np.mean(st3.batch_sizes)) if st3.batch_sizes else 0.0
        med_ratio = float(np.median(st3.trust_ratios)) if st3.trust_ratios else 0.0
        eff_size = getattr(st3, "effective_size", len(T3)) or len(T3)
        eff_ratio = getattr(st3, "effective_ratio", eff_size / N_train)
        bg_size = getattr(st3, "background_size", 0)
        bg_overlap = getattr(st3, "background_overlap", 0)
        bg_only = getattr(st3, "background_only_size", 0)
        print(
            f"[P2L+Grad+TR-Uniform+BgHybrid-Eps] obj={obj3:.6e} "
            f"|T|={len(T3):5d} ({len(T3)/N_train:.3f}) "
            f"|U|={bg_size:5d} overlap={bg_overlap:5d} U-only={bg_only:5d} "
            f"|T∪U|={eff_size:5d} ({eff_ratio:.3f}) "
            f"||beta||={np.linalg.norm(beta3):.3e} "
            f"RMSE={ev3['rmse_test_orig']:.3f}K R2={ev3['r2_test']:.4f} tube={ev3['tube_violation_frac_test']:.3f} "
            f"time={st3.total_time:.3f}s "
            f"(iters={st3.outer_iters}, avg_b={avg_b:.1f}, med_ratio={med_ratio:.2f}, "
            f"score_time={st3.score_time:.3f}s, solve={st3.solve_time:.3f}s, "
            f"polish={getattr(st3, 'polish_time', 0.0):.3f}s, "
            f"selected={getattr(st3, 'selected_polish_mode', str(getattr(st3, 'final_polish_mode', '?')))} )"
        )

        if run_pafo_select_cvxpy_polish:
            beta4, bias4, C4, w4, obj4, st4 = pafo_select_cvxpy_polish_baseline(
                X_train, y_train,
                T=T3,
                beta_warm=beta3,
                bias_warm=bias3,
                rho=rho,
                delta=delta,
                l2=l2,
                background_size=pafo_select_cvxpy_background_size,
                seed=coreset_seed,
                solver_preference=solver_pref,
                base_stats=st3,
            )
            ev4 = evaluate_regression(X_train, y_train, X_test, y_test, beta4, bias4, y_scaler, delta=delta)
            _append_result(results, "PAFO-select+CVXPy-polish", rho, obj4, beta4, bias4, ev4, st4, N_train, T=C4)
            print(
                f"[PAFO-select+CVXPy-polish] obj={obj4:.6e} "
                f"|C|={len(C4):5d} ({len(C4)/N_train:.3f}) "
                f"||beta||={np.linalg.norm(beta4):.3e} "
                f"RMSE={ev4['rmse_test_orig']:.3f}K R2={ev4['r2_test']:.4f} tube={ev4['tube_violation_frac_test']:.3f} "
                f"time={st4.total_time:.3f}s "
                f"(active={st4.score_time:.3f}s, solve={st4.solve_time:.3f}s, "
                f"solver={getattr(st4, 'used_solver', '?')})"
            )

    if run_pafo_quality_grid:
        for rr in pafo_quality_grid_rhos:
            run_pafo_quality_grid_at_rho(
                X_train, y_train, X_test, y_test, y_scaler,
                rho=float(rr), delta=delta, l2=l2,
                tau_score=tau_score, score_mode=score_mode,
                stop_quantile=stop_quantile, max_add=max_add,
            )

    if make_plots:
        make_metric_plots(results, methods, output_dir=plot_output_dir, show_plots=show_plots)

    if run_pareto_sweep:
        pareto_records = run_pareto_comparison(
            X_train, y_train, X_test, y_test, y_scaler,
            rho_values=pareto_rho_values,
            delta=delta,
            l2=l2,
            N_train=N_train,
            solver_preference=solver_pref,
            coreset_ratio_grid=pareto_coreset_ratio_grid,
            coreset_seed=coreset_seed,
            run_cvxpy_coresets=True,
            run_adam_coresets=True,
            coreset_adam_steps=coreset_adam_steps,
            coreset_adam_batch_size=coreset_adam_batch_size,
            coreset_adam_lr=coreset_adam_lr,
            coreset_adam_lr_decay=coreset_adam_lr_decay,
            run_pafo_grid=True,
        )
        make_pareto_plots(pareto_records, output_dir=pareto_output_dir, show_plots=show_plots)


if __name__ == "__main__":
    main()
