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


def _appliances_dataframe_to_X_y(df):
    import pandas as pd

    if "Appliances" not in df.columns:
        raise ValueError("Expected target column 'Appliances' in energydata_complete.csv")

    df = df.copy()
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")


        hour = dt.dt.hour.fillna(0).to_numpy(dtype=np.float64) + dt.dt.minute.fillna(0).to_numpy(dtype=np.float64) / 60.0
        dow = dt.dt.dayofweek.fillna(0).to_numpy(dtype=np.float64)
        df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        df = df.drop(columns=["date"])

    y = df["Appliances"].to_numpy(dtype=np.float64)
    X_df = df.drop(columns=["Appliances"])


    X_df = X_df.select_dtypes(include=["number"])
    X = X_df.to_numpy(dtype=np.float64)
    return X, y


def load_uci_appliances_energy(
    random_state: int = 0,
    test_size: float = 0.2,
    max_samples: Optional[int] = None,
):
    import os
    import pandas as pd

    script_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(script_dir, "energydata_complete.csv"),
        os.path.join(script_dir, "appliances+energy+prediction", "energydata_complete.csv"),
        os.path.join(script_dir, "appliances energy prediction", "energydata_complete.csv"),
        os.path.join(script_dir, "Appliances Energy Prediction", "energydata_complete.csv"),
        os.path.join(script_dir, "appliances_energy_prediction", "energydata_complete.csv"),
    ]

    csv_path = next((path for path in possible_paths if os.path.exists(path)), None)

    if csv_path is not None:
        print(f"Loading local UCI Appliances Energy Prediction data from: {csv_path}")
        df = pd.read_csv(csv_path)
        X, y = _appliances_dataframe_to_X_y(df)
    else:
        raise FileNotFoundError("No local Appliances Energy CSV found. Configure dataset.local_path in pafo_dro.")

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
    X_aug = np.column_stack([X, np.ones(X.shape[0])])
    reg = float(ridge) * np.eye(X_aug.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
    return theta[:-1].astype(np.float64), float(theta[-1])


def apply_training_attack_huber_regression(
    X: np.ndarray,
    y: np.ndarray,
    delta: float,
    attack_mode: str = "gaussian_huber_boundary_target",
    gaussian_feature_std: float = 0.25,
    random_target_fraction: float = 0.0,
    random_target_std: float = 1.0,
    huber_boundary_fraction: float = 0.10,
    huber_attack_strength: Optional[float] = None,
    leverage_fraction: float = 0.0,
    leverage_attack_strength: float = 1.0,
    outlier_fraction: float = 0.0,
    outlier_x_scale: float = 3.0,
    outlier_y_scale: float = 5.0,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    mode = str(attack_mode or "clean").lower()
    X_clean = np.asarray(X, dtype=np.float64)
    y_clean = np.asarray(y, dtype=np.float64).reshape(-1)
    X_corrupt = X_clean.copy()
    y_corrupt = y_clean.copy()
    n, d = X_corrupt.shape

    if mode not in {
        "clean",
        "gaussian",
        "random_target",
        "gaussian_random_target",
        "huber_boundary_target",
        "gaussian_huber_boundary_target",
        "leverage_target",
        "outlier_injection",
        "gaussian_huber_boundary_outlier",
    }:
        raise ValueError(
            "attack_mode must be one of: clean, gaussian, random_target, "
            "gaussian_random_target, huber_boundary_target, gaussian_huber_boundary_target, "
            "leverage_target, outlier_injection, gaussian_huber_boundary_outlier."
        )

    beta_ref, bias_ref = _fit_reference_least_squares(X_clean, y_clean)
    resid_ref = X_clean @ beta_ref + bias_ref - y_clean
    ref_rmse = float(np.sqrt(np.mean(resid_ref * resid_ref)))
    ref_tail = float(np.mean(np.abs(resid_ref) > float(delta)))

    num_random_target = 0
    num_huber_boundary = 0
    num_leverage = 0
    num_outliers = 0
    huber_boundary_idx = np.array([], dtype=int)

    if mode in {"gaussian", "gaussian_random_target", "gaussian_huber_boundary_target", "gaussian_huber_boundary_outlier"}:
        if float(gaussian_feature_std) > 0.0:
            X_corrupt += rng.normal(0.0, float(gaussian_feature_std), size=X_corrupt.shape)

    if mode in {"random_target", "gaussian_random_target"}:
        frac = float(random_target_fraction)
        if not 0.0 <= frac <= 1.0:
            raise ValueError("random_target_fraction must be in [0, 1].")
        num_random_target = int(round(frac * n))
        if num_random_target > 0:
            idx = rng.choice(n, size=num_random_target, replace=False)
            y_corrupt[idx] += rng.normal(0.0, float(random_target_std), size=num_random_target)

    if mode in {"huber_boundary_target", "gaussian_huber_boundary_target", "gaussian_huber_boundary_outlier"}:
        frac = float(huber_boundary_fraction)
        if not 0.0 <= frac <= 1.0:
            raise ValueError("huber_boundary_fraction must be in [0, 1].")
        num_huber_boundary = int(round(frac * n))
        if num_huber_boundary > 0:
            boundary_score = np.abs(np.abs(resid_ref) - float(delta))
            huber_boundary_idx = np.argsort(boundary_score)[:num_huber_boundary].astype(int)
            strength = float(huber_attack_strength) if huber_attack_strength is not None else max(2.0 * float(delta), 1.0)
            direction = np.sign(resid_ref[huber_boundary_idx])
            zero = direction == 0.0
            if np.any(zero):
                direction[zero] = rng.choice([-1.0, 1.0], size=int(np.sum(zero)))


            y_corrupt[huber_boundary_idx] -= direction * strength

    if mode == "leverage_target":
        frac = float(leverage_fraction)
        if not 0.0 <= frac <= 1.0:
            raise ValueError("leverage_fraction must be in [0, 1].")
        num_leverage = int(round(frac * n))
        if num_leverage > 0:
            leverage_score = np.linalg.norm(X_clean, axis=1)
            idx = np.argsort(leverage_score)[-num_leverage:]
            signs = rng.choice([-1.0, 1.0], size=num_leverage)
            y_corrupt[idx] += signs * float(leverage_attack_strength)

    if mode in {"outlier_injection", "gaussian_huber_boundary_outlier"}:
        frac = float(outlier_fraction)
        if not 0.0 <= frac <= 1.0:
            raise ValueError("outlier_fraction must be in [0, 1].")
        num_outliers = int(round(frac * n))
        if num_outliers > 0:
            X_out = rng.normal(0.0, float(outlier_x_scale), size=(num_outliers, d))
            y_out = rng.normal(0.0, float(outlier_y_scale), size=num_outliers)
            X_corrupt = np.vstack([X_corrupt, X_out])
            y_corrupt = np.concatenate([y_corrupt, y_out])

    info = {
        "attack_mode": mode,
        "gaussian_feature_std": float(gaussian_feature_std) if mode != "clean" else 0.0,
        "random_target_fraction": float(random_target_fraction),
        "random_target_std": float(random_target_std),
        "num_random_target": int(num_random_target),
        "huber_boundary_fraction": float(huber_boundary_fraction),
        "huber_attack_strength": float(huber_attack_strength) if huber_attack_strength is not None else max(2.0 * float(delta), 1.0),
        "num_huber_boundary": int(num_huber_boundary),
        "leverage_fraction": float(leverage_fraction),
        "leverage_attack_strength": float(leverage_attack_strength),
        "num_leverage": int(num_leverage),
        "outlier_fraction": float(outlier_fraction),
        "num_outliers": int(num_outliers),
        "seed": int(seed),
        "ref_rmse_std": float(ref_rmse),
        "ref_tail_frac": float(ref_tail),
    }
    return X_corrupt, y_corrupt, info


def huber_loss_and_psi(residuals: np.ndarray, delta: float):
    abs_r = np.abs(residuals)
    quad = abs_r <= delta
    loss = np.empty_like(residuals, dtype=np.float64)
    loss[quad] = 0.5 * residuals[quad] ** 2
    loss[~quad] = delta * abs_r[~quad] - 0.5 * delta ** 2
    psi = np.clip(residuals, -delta, delta)
    return loss, psi


def robust_linreg_objective(X, y, beta, bias, rho, delta, l2=0.0) -> float:
    residuals = X @ beta + bias - y
    losses, _ = huber_loss_and_psi(residuals, delta)
    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    return float(np.mean(losses) + rho * delta * radius + 0.5 * l2 * np.dot(beta, beta))


def robust_linreg_grad(X, y, beta, bias, rho, delta, l2=0.0):
    n = max(1, X.shape[0])
    residuals = X @ beta + bias - y
    _, psi = huber_loss_and_psi(residuals, delta)
    grad_beta = (X.T @ psi) / n
    grad_bias = float(np.mean(psi))

    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    grad_beta += rho * delta * beta / radius
    if l2 > 0:
        grad_beta += l2 * beta

    return grad_beta, grad_bias


def per_sample_huber_losses(X, y, beta, bias, delta):
    residuals = X @ beta + bias - y
    losses, _ = huber_loss_and_psi(residuals, delta)
    return losses


def per_sample_huber_subgradients(X, y, beta, bias, delta):
    residuals = X @ beta + bias - y
    _, psi = huber_loss_and_psi(residuals, delta)
    return np.column_stack([psi[:, None] * X, psi])


def per_sample_active_scores(X, y, beta, bias, delta, score_mode: str = "abs_residual"):
    residuals = X @ beta + bias - y

    if score_mode == "abs_residual":
        return np.abs(residuals)
    if score_mode in ("capped_abs_residual", "capped_residual", "capped_abs"):


        return np.minimum(np.abs(residuals), 2.0 * float(delta))

    losses, psi = huber_loss_and_psi(residuals, delta)

    if score_mode == "huber_loss":
        return losses
    if score_mode == "clipped_residual":
        return np.abs(psi)
    if score_mode == "influence_norm":
        x_aug_norm = np.sqrt(np.sum(X * X, axis=1) + 1.0)
        return np.abs(psi) * x_aug_norm

    raise ValueError(
        "Unknown score_mode. Expected one of: "
        "'abs_residual', 'capped_abs_residual', 'huber_loss', 'clipped_residual', 'influence_norm'."
    )


def predict(X, beta, bias):
    return X @ beta + bias


def pack(beta, bias):
    return np.concatenate([beta, np.array([bias], dtype=np.float64)])


def unpack(theta):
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
                prob.solve(solver=solver, verbose=verbose, eps=1e-4, max_iters=20000)
            else:
                prob.solve(solver=solver, verbose=verbose)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return solver
        except Exception:
            continue

    raise RuntimeError(
        f"CVXPy failed to solve problem. Tried installed solvers: {tried}; status={prob.status}"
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
    beta = cp.Variable(d)
    bias = cp.Variable()
    residuals = X @ beta + bias - y

    huber_term = cp.sum(0.5 * cp.huber(residuals, delta)) / n
    dro_reg = rho * delta * cp.norm(cp.hstack([beta, np.array([1.0])]), 2)
    ridge = 0.5 * l2 * cp.sum_squares(beta)

    constraints = []
    if theta_radius is not None:
        constraints.append(cp.norm(cp.hstack([beta, bias]), 2) <= float(theta_radius))
    prob = cp.Problem(cp.Minimize(huber_term + dro_reg + ridge), constraints)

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
    return float(L_data + rho * delta + l2 + 1e-12)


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

    losses_T, _ = huber_loss_and_psi(X[T_idx] @ beta + bias - y[T_idx], delta)
    losses_U, _ = huber_loss_and_psi(X[background_idx] @ beta + bias - y[background_idx], delta)
    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    return float(
        omega_T * np.mean(losses_T)
        + (1.0 - omega_T) * np.mean(losses_U)
        + rho * delta * radius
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
    _, psi_T = huber_loss_and_psi(rT, delta)
    grad_beta_T = (X[T_idx].T @ psi_T) / max(1, T_idx.size)
    grad_bias_T = float(np.mean(psi_T)) if T_idx.size else 0.0

    rU = X[background_idx] @ beta + bias - y[background_idx]
    _, psi_U = huber_loss_and_psi(rU, delta)
    grad_beta_U = (X[background_idx].T @ psi_U) / max(1, background_idx.size)
    grad_bias_U = float(np.mean(psi_U)) if background_idx.size else 0.0

    grad_beta = omega_T * grad_beta_T + (1.0 - omega_T) * grad_beta_U
    grad_bias = omega_T * grad_bias_T + (1.0 - omega_T) * grad_bias_U

    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    grad_beta += rho * delta * beta / radius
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
    metric: str = "huber",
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
    if metric in ("tail", "tail_frac", "violation"):
        return float(np.mean(np.abs(r) > float(delta)))
    if metric in ("huber", "robust", "objective", "val_obj"):
        losses, _ = huber_loss_and_psi(r, delta)
        radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
        return float(np.mean(losses) + rho * delta * radius + 0.5 * l2 * float(np.dot(beta, beta)))
    raise ValueError("hybrid_validation_metric must be one of: 'huber', 'rmse', 'mae', 'tail'.")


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


def _weighted_huber_objective_cvxpy(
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


    weighted_huber = cp.sum(cp.multiply(weights, 0.5 * cp.huber(residuals, delta)))
    dro_reg = rho * delta * cp.norm(cp.hstack([beta, np.array([1.0])]), 2)
    ridge = 0.5 * l2 * cp.sum_squares(beta)
    constraints = []
    if theta_radius is not None:
        constraints.append(cp.norm(cp.hstack([beta, bias]), 2) <= float(theta_radius))
    prob = cp.Problem(cp.Minimize(weighted_huber + dro_reg + ridge), constraints)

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


def construct_huber_dualcore_layer_coreset(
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
    anchor_losses, _ = huber_loss_and_psi(anchor_resid, delta)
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


def huber_query_h_paper(X, y, beta, b_val, delta):
    y_pred = np.dot(X, beta) + b_val
    z = np.absolute(y_pred - np.asarray(y).reshape(-1))
    huber_loss_vec = np.zeros(z.shape, dtype=np.float64)
    idx_l = np.where(z > delta)[0]
    idx_s = np.where(z <= delta)[0]
    huber_loss_vec[idx_l] = delta * (z[idx_l] - 0.5 * delta)
    huber_loss_vec[idx_s] = (z[idx_s] ** 2) * 0.5
    return huber_loss_vec


def huber_coreset_paper_exact(X, y, coreset_size, beta, b_val, delta, seed: int = 0, quiet: bool = True):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    y_col = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    n, d = X.shape
    coreset_size = int(max(1, min(n, round(float(coreset_size)))))

    f = np.asarray(huber_query_h_paper(X, y_col.squeeze(), beta, b_val, delta), dtype=np.float64).reshape(-1)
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


    raise RuntimeError("Internal sentinel: use huber_coreset_paper_exact_indices instead.")


def huber_coreset_paper_exact_indices(X, y, coreset_size, beta, b_val, delta, seed: int = 0, quiet: bool = True):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = X.shape
    coreset_size = int(max(1, min(n, round(float(coreset_size)))))

    f = np.asarray(huber_query_h_paper(X, y, beta, b_val, delta), dtype=np.float64).reshape(-1)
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


def construct_huber_dualcore_paper_coreset(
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
        beta_anchor, bias_anchor, anchor_solve_time, anchor_used_solver, anchor_status = _weighted_huber_objective_cvxpy(
            X[anchor_idx], y[anchor_idx], anchor_weights,
            rho=rho, delta=delta, l2=l2,
            theta0=None, solver_preference=solver_preference,
        )
        diag["anchor_status"] = anchor_status
    anchor_time = time.perf_counter() - t0


    t1 = time.perf_counter()
    idx, paper_weights, layer_diag = huber_coreset_paper_exact_indices(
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
    _, psi = huber_loss_and_psi(residuals, delta)
    weighted_psi = weights * psi

    grad_beta = X.T @ weighted_psi
    grad_bias = float(np.sum(weighted_psi))

    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    grad_beta += rho * delta * beta / radius
    if l2 > 0:
        grad_beta += l2 * beta
    return grad_beta, grad_bias


def weighted_robust_linreg_objective(X, y, weights, beta, bias, rho, delta, l2=0.0) -> float:
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / float(np.sum(weights))
    residuals = X @ beta + bias - y
    losses, _ = huber_loss_and_psi(residuals, delta)
    radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
    return float(np.sum(weights * losses) + rho * delta * radius + 0.5 * l2 * np.dot(beta, beta))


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
    coreset_ratio: float = 0.10,
    coreset_kind: str = "dualcore_huber_layer",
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
    elif coreset_kind == "dualcore_huber_layer":
        idx, weights = construct_huber_dualcore_layer_coreset(
            X, y, delta=delta, coreset_ratio=coreset_ratio, seed=seed, theta_anchor=theta_anchor
        )
        stats.score_time = time.perf_counter() - t0
    elif coreset_kind == "dualcore_huber_paper":
        idx, weights, diag = construct_huber_dualcore_paper_coreset(
            X, y, rho=rho, delta=delta, coreset_ratio=coreset_ratio, seed=seed,
            l2=l2, solver_preference="MOSEK", anchor_solver="cvxpy"
        )
        stats.score_time = float(diag.get("construct_time", time.perf_counter() - t0))
        stats.anchor_time = float(diag.get("anchor_time", 0.0))
        stats.anchor_solve_time = float(diag.get("anchor_solve_time", 0.0))
        stats.layer_time = float(diag.get("layer_time", 0.0))
        stats.anchor_used_solver = str(diag.get("anchor_used_solver", ""))
    else:
        raise ValueError("Unknown coreset_kind. Use 'uniform', 'dualcore_huber_layer', or 'dualcore_huber_paper'.")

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
    coreset_kind: str = "dualcore_huber_layer",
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
    elif coreset_kind == "dualcore_huber_layer":
        idx, weights = construct_huber_dualcore_layer_coreset(
            X, y, delta=delta, coreset_ratio=coreset_ratio, seed=seed, theta_anchor=theta_anchor
        )
        stats.score_time = time.perf_counter() - t0
        stats.construct_time = stats.score_time
    elif coreset_kind == "dualcore_huber_paper":
        idx, weights, diag = construct_huber_dualcore_paper_coreset(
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
        raise ValueError("Unknown coreset_kind. Use 'uniform', 'dualcore_huber_layer', or 'dualcore_huber_paper'.")

    beta, bias, solve_time, used_solver, status = _weighted_huber_objective_cvxpy(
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
    stop_rule: str = "quantile",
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
        if rem_scores.size == 0:
            break
        if str(stop_rule).lower() in ("max", "p2l", "preferent"):
            stop_score = float(np.max(rem_scores))
        else:


            stop_score = float(np.quantile(rem_scores, stop_quantile))
        if stop_score <= tau_score:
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
        b = min(int(bootstrap_batch), int(sorted_remaining_idx.size), int(max_add_remaining))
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
    score_mode: str = "abs_residual",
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
    final_polish_mode: str = "mixed_lbfgs",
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


    background_size: int = 4096,
    background_batch: Optional[int] = 2048,
    mixed_polish_omega: float = 0.6,
    use_background_set: bool = False,


    representative_batch_fraction: float = 0.0,
    warm_start_mode: str = "least_squares",
    restore_prepolish_if_worse: bool = True,
    prepolish_validation_size: int = 4096,
    prepolish_validation_metric: str = "rmse",


    polish_switch_rho: float = 1e-2,
    hybrid_validation_size: int = 2048,
    hybrid_validation_metric: str = "huber",
    candidate_batch_sizes=(256, 512, 1024, 2048),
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
    monitor_top_q=256,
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

    stats = TimerStats()
    t_total0 = time.perf_counter()

    in_T = np.zeros(N, dtype=bool)
    T: list[int] = []

    beta = np.zeros(d, dtype=np.float64)
    bias = 0.0
    if str(warm_start_mode or "zero").lower() in ("least_squares", "ls", "ridge_ls", "ols"):


        try:
            beta, bias = _fit_reference_least_squares(X, y)
        except Exception:
            beta = np.zeros(d, dtype=np.float64)
            bias = 0.0
    beta, bias = unpack(project_theta_radius(pack(beta, bias), theta_radius))

    batch_cap = int(batch_cap_init)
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
        alpha = alpha_low_rho
    elif rho <= rho_mid_threshold:
        alpha = alpha_mid_rho
    else:
        alpha = alpha_high_rho

    outer_iter = 0
    R_aug = float(np.max(np.sqrt(np.sum(X * X, axis=1) + 1.0))) if X.size else np.sqrt(2.0)
    G_l = float(delta) * R_aug

    def oracle_quantities(T_idx: np.ndarray):
        loss_grads = per_sample_huber_subgradients(X[T_idx], y[T_idx], beta, bias, delta)
        g_T_loss = np.mean(loss_grads, axis=0)
        radius = np.sqrt(float(np.dot(beta, beta)) + 1.0)
        shared_beta = float(rho) * float(delta) * beta / radius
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
        value = float(rho) * float(delta) * radius + 0.5 * float(l2) * float(np.dot(beta_eval, beta_eval))
        grad_beta = float(rho) * float(delta) * beta_eval / radius
        if l2 > 0:
            grad_beta = grad_beta + float(l2) * beta_eval
        return value, pack(grad_beta, 0.0)

    def bundle_mean_loss_components(theta_eval: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
        beta_eval, bias_eval = unpack(theta_eval)
        losses = per_sample_huber_losses(X[idx], y[idx], beta_eval, bias_eval, delta)
        loss_grads = per_sample_huber_subgradients(X[idx], y[idx], beta_eval, bias_eval, delta)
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
        objective_losses = per_sample_huber_losses(X, y, beta, bias, delta)
        stats.score_time += time.perf_counter() - t0

        stop_values = objective_losses if use_oracle_safe_prefix else scores
        rem_scores = stop_values[~in_T]
        if rem_scores.size == 0:
            break
        if str(stop_rule).lower() in ("max", "p2l", "preferent"):
            stop_score = float(np.max(rem_scores))
        else:


            stop_score = float(np.quantile(rem_scores, stop_quantile))
        if stop_score <= tau_score:
            termination_reason = "p2l_stop_satisfied"
            p2l_stop_satisfied = True
            certified_run = bool(use_oracle_safe_prefix)
            break

        T_idx = np.array(T, dtype=int)
        bootstrap = (len(T) == 0) if use_oracle_safe_prefix else ((outer_iter < bootstrap_outer_iters) or (len(T) < bootstrap_min_T))

        t0 = time.perf_counter()
        if use_gradient_shock and not bootstrap:
            sorted_rem = np.where(~in_T)[0]
            rank_values = objective_losses if use_oracle_safe_prefix else scores
            if use_oracle_safe_prefix:
                sorted_rem = sorted_rem[objective_losses[sorted_rem] > float(tau_score)]
            sorted_rem = sorted_rem[np.lexsort((sorted_rem, -rank_values[sorted_rem]))]
            if use_oracle_safe_prefix:
                target_residual_band, target_growth_batch = residual_band_after_correction(
                    correction_epsilon,
                    H_k,
                    len(T),
                    int(sorted_rem.size),
                )
                sigma_k = float(target_residual_band) - float(residual)
                one_point_required = H_k / float(len(T) + 1)
                cap_theory = certified_safe_prefix_cap(
                    len(T),
                    int(sorted_rem.size),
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
                        int(sorted_rem.size),
                        residual_budget_shock_clip_eps,
                    )
                    cap_absolute = residual_budget_max_batch_absolute if residual_budget_max_batch_absolute is not None else max_batch_absolute
                    cap_fraction = residual_budget_max_batch_fraction_remaining if residual_budget_max_batch_fraction_remaining is not None else max_batch_fraction_of_T
                    b = apply_engineering_batch_caps(
                        cap_theory,
                        len(T),
                        int(sorted_rem.size),
                        int(max_add - len(T)),
                        cap_absolute,
                        cap_fraction,
                    )
                    if b <= 0 and bool(residual_budget_allow_uncertified_growth) and sorted_rem.size > 0:
                        b = min(int(residual_budget_min_batch_if_certified), int(sorted_rem.size), int(max_add - len(T)))
            else:
                cap_theory = shock_batch_cap(
                    len(T),
                    int(sorted_rem.size),
                    current_shock_fraction,
                    None if use_adaptive_shock else int(max_batch_absolute),
                    None if use_adaptive_shock else float(max_batch_fraction_of_T),
                )
                b = min(int(cap_theory), int(max_add - len(T)))
            if b > 0:
                losses_T = objective_losses[T_idx] if T_idx.size else np.array([], dtype=np.float64)
                prefix_losses = objective_losses[sorted_rem[:b]]
                mean_T = float(np.mean(losses_T)) if losses_T.size else 0.0
                pred_delta = float((b / float(len(T) + b)) * max(0.0, float(np.mean(prefix_losses)) - mean_T))
                target = float(current_shock_fraction) * G_l
                shock_fractions.append(float(current_shock_fraction))
                worst_shock_hat = selected_history_worst_case_shock(len(T), b, H_k) if use_oracle_safe_prefix else worst_case_stationarity_shock(len(T), b, G_l)
                shock_hat = stationarity_shock(
                    per_sample_huber_subgradients(X[T_idx], y[T_idx], beta, bias, delta),
                    per_sample_huber_subgradients(X[sorted_rem[:b]], y[sorted_rem[:b]], beta, bias, delta),
                )
                if use_oracle_safe_prefix:
                    T_union_diag = np.concatenate([T_idx, sorted_rem[:b].astype(int)])
                    _, _, next_residual, _ = oracle_quantities(T_union_diag)
                shock_values.append(shock_hat)
            else:
                pred_delta = 0.0
                target = 0.0
                shock_hat = 0.0
        else:
            b, pred_delta, target, sorted_rem = choose_batch_size_trust_region_score(
                scores=scores,
                objective_losses=objective_losses,
                in_T=in_T,
                T_idx=T_idx,
                candidate_batch_sizes=candidate_batch_sizes,
                batch_cap=batch_cap,
                max_add_remaining=max_add - len(T),
                alpha=alpha,
                max_batch_absolute=max_batch_absolute,
                max_batch_fraction_of_T=max_batch_fraction_of_T,
                bootstrap=bootstrap,
                bootstrap_batch=bootstrap_batch,
                pafo_tau_floor=pafo_tau_floor,
            )
        if b <= 0:
            if use_oracle_safe_prefix:
                termination_reason = "optimization_failure_no_certified_growth"
                certified_run = False
            break


        batch = sorted_rem[:b].astype(int)
        assert np.array_equal(batch, sorted_rem[:batch.size])
        b = int(batch.size)


        T_before_update = np.concatenate([T_idx, batch]).astype(int) if T_idx.size else batch.astype(int)
        obj_before_update = robust_linreg_objective(
            X[T_before_update], y[T_before_update], beta, bias, rho, delta, l2=l2
        )
        stats.select_time += time.perf_counter() - t0

        for j in batch:
            in_T[int(j)] = True
            T.append(int(j))

        T_idx = np.array(T, dtype=int)
        if (use_adaptive_shock or use_residual_budget or use_oracle_safe_prefix) and not bootstrap:
            adaptive_trace.append({
                "outer_iter": int(stats.outer_iters),
                "active_size_before": int(T_idx.size - b),
                "active_size_after": int(T_idx.size),
                "batch_size": int(b),
                "G_loss": float(G_l),
                "selected_loss_grad_norm": float(np.linalg.norm(g_T_loss)) if use_oracle_safe_prefix else float("nan"),
                "H_k": float(H_k) if use_oracle_safe_prefix else float("nan"),
                "violating_remaining_count": int(sorted_rem.size) if use_oracle_safe_prefix else -1,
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
                "batch_size_actual": int(b),
                "B_cap": int(b),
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


        if not use_gradient_shock:
            t0 = time.perf_counter()
            beta, bias = gradient_steps_on_T(
                X, y,
                T_idx=T_idx,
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

        obj_after_update = robust_linreg_objective(
            X[T_idx], y[T_idx], beta, bias, rho, delta, l2=l2
        )
        actual_progress = max(0.0, float(obj_before_update - obj_after_update))
        ratio = actual_progress / max(pred_delta, trust_eps)
        ratio = float(np.clip(ratio, -ratio_clip, ratio_clip))

        stats.batch_sizes.append(int(b))
        stats.trust_ratios.append(float(ratio))

        if not bootstrap and not use_gradient_shock:
            if ratio < trust_eta_low:
                batch_cap = max(1, int(np.floor(trust_shrink * batch_cap)))
                stats.trust_shrinks += 1
            elif ratio > trust_eta_high:
                batch_cap = min(max_batch_absolute, int(np.ceil(trust_grow * batch_cap)))
                stats.trust_grows += 1

        if debug_print:
            print(
                f"[Pref-PAFO] iter={outer_iter:03d} |T|={len(T):5d} b={b:4d} cap={batch_cap:4d} "
                f"pred={pred_delta:.3e} target={target:.3e} "
                f"actual={actual_progress:.3e} ratio={ratio:.3f} bootstrap={bootstrap}"
            )

        outer_iter += 1


    T_idx = np.array(T, dtype=int)
    polish_time = 0.0

    pre_polish_beta = beta.copy()
    pre_polish_bias = float(bias)
    val_idx_for_restore = np.array([], dtype=int)
    pre_polish_val = np.inf
    if restore_prepolish_if_worse and T_idx.size > 0:
        val_size = min(int(prepolish_validation_size), N)
        val_idx_for_restore = rng.choice(N, size=val_size, replace=False)
        pre_polish_val = final_polish_validation_metric(
            X, y, val_idx_for_restore, pre_polish_beta, pre_polish_bias,
            rho, delta, l2=l2, metric=prepolish_validation_metric
        )


    background_idx_for_stats = np.array([], dtype=int)

    if final_polish_mode is not None and str(final_polish_mode).lower() != "none" and T_idx.size > 0:
        t_polish0 = time.perf_counter()
        mode = str(final_polish_mode).lower()

        if mode in ("rho_switch", "hybrid_switch", "auto_switch"):


            selected_mode = "mixed_adam" if float(rho) < float(polish_switch_rho) else "mixed_lbfgs"
            stats.hybrid_policy = "rho_switch"
            stats.selected_polish_mode = selected_mode
            if use_background_set and int(background_size) > 0:
                bg_size = min(int(background_size), N)
                background_idx = rng.choice(N, size=bg_size, replace=False)
            else:
                background_idx = np.array([], dtype=int)
            background_idx_for_stats = np.asarray(background_idx, dtype=int)

            if selected_mode == "mixed_adam":
                beta, bias = polish_mixed_adam(
                    X, y,
                    T_idx=T_idx,
                    background_idx=background_idx,
                    beta=beta,
                    bias=bias,
                    rho=rho,
                    delta=delta,
                    steps=int(final_polish_steps),
                    l2=l2,
                    batch_T=final_polish_batch,
                    batch_bg=background_batch,
                    omega_T=mixed_polish_omega,
                    lr=final_adam_lr,
                    beta1=final_adam_beta1,
                    beta2=final_adam_beta2,
                    eps=final_adam_eps,
                    lr_decay=final_adam_lr_decay,
                    early_stop_every=final_polish_early_stop_every,
                    early_stop_patience=final_polish_early_stop_patience,
                    early_stop_rel_tol=final_polish_early_stop_rel_tol,
                    rng=rng,
                )
            else:
                beta, bias, _, lbfgs_res = polish_mixed_lbfgs(
                    X, y,
                    T_idx=T_idx,
                    background_idx=background_idx,
                    beta=beta,
                    bias=bias,
                    rho=rho,
                    delta=delta,
                    l2=l2,
                    omega_T=mixed_polish_omega,
                    maxiter=int(final_lbfgs_maxiter),
                    ftol=float(final_lbfgs_ftol),
                    gtol=float(final_lbfgs_gtol),
                )
                stats.lbfgs_nit = int(getattr(lbfgs_res, "nit", 0)) if lbfgs_res is not None else 0
                stats.lbfgs_nfev = int(getattr(lbfgs_res, "nfev", 0)) if lbfgs_res is not None else 0
                stats.lbfgs_status = str(getattr(lbfgs_res, "message", "")) if lbfgs_res is not None else ""

        elif mode in ("mixed_auto", "auto", "validation_auto", "validate_polish", "hybrid_validate"):


            stats.hybrid_policy = "validation_auto"
            if use_background_set and int(background_size) > 0:
                bg_size = min(int(background_size), N)
                background_idx = rng.choice(N, size=bg_size, replace=False)
            else:
                background_idx = np.array([], dtype=int)
            background_idx_for_stats = np.asarray(background_idx, dtype=int)
            val_size = min(int(hybrid_validation_size), N)
            val_idx = rng.choice(N, size=val_size, replace=False)
            beta0 = beta.copy()
            bias0 = float(bias)

            t_candidate = time.perf_counter()
            beta_adam, bias_adam = polish_mixed_adam(
                X, y,
                T_idx=T_idx,
                background_idx=background_idx,
                beta=beta0.copy(),
                bias=bias0,
                rho=rho,
                delta=delta,
                steps=int(final_polish_steps),
                l2=l2,
                batch_T=final_polish_batch,
                batch_bg=background_batch,
                omega_T=mixed_polish_omega,
                lr=final_adam_lr,
                beta1=final_adam_beta1,
                beta2=final_adam_beta2,
                eps=final_adam_eps,
                lr_decay=final_adam_lr_decay,
                early_stop_every=final_polish_early_stop_every,
                early_stop_patience=final_polish_early_stop_patience,
                early_stop_rel_tol=final_polish_early_stop_rel_tol,
                rng=rng,
            )
            stats.adam_polish_time = time.perf_counter() - t_candidate
            val_adam = final_polish_validation_metric(
                X, y, val_idx, beta_adam, bias_adam, rho, delta, l2=l2, metric=hybrid_validation_metric
            )

            t_candidate = time.perf_counter()
            beta_lbfgs, bias_lbfgs, _, lbfgs_res = polish_mixed_lbfgs(
                X, y,
                T_idx=T_idx,
                background_idx=background_idx,
                beta=beta0.copy(),
                bias=bias0,
                rho=rho,
                delta=delta,
                l2=l2,
                omega_T=mixed_polish_omega,
                maxiter=int(final_lbfgs_maxiter),
                ftol=float(final_lbfgs_ftol),
                gtol=float(final_lbfgs_gtol),
            )
            stats.lbfgs_polish_time = time.perf_counter() - t_candidate
            stats.lbfgs_nit = int(getattr(lbfgs_res, "nit", 0)) if lbfgs_res is not None else 0
            stats.lbfgs_nfev = int(getattr(lbfgs_res, "nfev", 0)) if lbfgs_res is not None else 0
            stats.lbfgs_status = str(getattr(lbfgs_res, "message", "")) if lbfgs_res is not None else ""
            val_lbfgs = final_polish_validation_metric(
                X, y, val_idx, beta_lbfgs, bias_lbfgs, rho, delta, l2=l2, metric=hybrid_validation_metric
            )

            stats.validation_metric = str(hybrid_validation_metric)
            stats.validation_score_adam = float(val_adam)
            stats.validation_score_lbfgs = float(val_lbfgs)
            if val_adam <= val_lbfgs:
                beta, bias = beta_adam, bias_adam
                stats.selected_polish_mode = "mixed_adam"
            else:
                beta, bias = beta_lbfgs, bias_lbfgs
                stats.selected_polish_mode = "mixed_lbfgs"

        elif mode in ("mixed_lbfgs", "bg_lbfgs", "background_lbfgs", "hybrid_lbfgs"):


            if use_background_set and int(background_size) > 0:
                bg_size = min(int(background_size), N)
                background_idx = rng.choice(N, size=bg_size, replace=False)
            else:
                background_idx = np.array([], dtype=int)
            background_idx_for_stats = np.asarray(background_idx, dtype=int)
            stats.selected_polish_mode = "mixed_lbfgs"
            beta, bias, _, lbfgs_res = polish_mixed_lbfgs(
                X, y,
                T_idx=T_idx,
                background_idx=background_idx,
                beta=beta,
                bias=bias,
                rho=rho,
                delta=delta,
                l2=l2,
                omega_T=mixed_polish_omega,
                maxiter=int(final_lbfgs_maxiter),
                ftol=float(final_lbfgs_ftol),
                gtol=float(final_lbfgs_gtol),
            )
            stats.lbfgs_nit = int(getattr(lbfgs_res, "nit", 0)) if lbfgs_res is not None else 0
            stats.lbfgs_nfev = int(getattr(lbfgs_res, "nfev", 0)) if lbfgs_res is not None else 0
            stats.lbfgs_status = str(getattr(lbfgs_res, "message", "")) if lbfgs_res is not None else ""

        elif mode in ("mixed_adam", "adam_mixed", "hybrid_adam", "background_adam"):


            if use_background_set and int(background_size) > 0:
                bg_size = min(int(background_size), N)
                background_idx = rng.choice(N, size=bg_size, replace=False)
            else:
                background_idx = np.array([], dtype=int)
            background_idx_for_stats = np.asarray(background_idx, dtype=int)
            stats.selected_polish_mode = "mixed_adam"
            beta, bias = polish_mixed_adam(
                X, y,
                T_idx=T_idx,
                background_idx=background_idx,
                beta=beta,
                bias=bias,
                rho=rho,
                delta=delta,
                steps=int(final_polish_steps),
                l2=l2,
                batch_T=final_polish_batch,
                batch_bg=background_batch,
                omega_T=mixed_polish_omega,
                lr=final_adam_lr,
                beta1=final_adam_beta1,
                beta2=final_adam_beta2,
                eps=final_adam_eps,
                lr_decay=final_adam_lr_decay,
                early_stop_every=final_polish_early_stop_every,
                early_stop_patience=final_polish_early_stop_patience,
                early_stop_rel_tol=final_polish_early_stop_rel_tol,
                rng=rng,
            )
        elif mode in ("adam", "adam_t", "adam_t_only", "t_adam"):

            beta, bias = polish_T_only_adam(
                X, y, T_idx, beta, bias, rho, delta,
                steps=int(final_polish_steps),
                l2=l2,
                batch_size=final_polish_batch,
                lr=final_adam_lr,
                beta1=final_adam_beta1,
                beta2=final_adam_beta2,
                eps=final_adam_eps,
                lr_decay=final_adam_lr_decay,
                rng=rng,
            )
        elif mode in ("minibatch_decay", "svmstyle", "svm_style", "minibatch_sqrt"):

            beta, bias = polish_T_only_minibatch_decayed(
                X, y, T_idx, beta, bias, rho, delta,
                steps=int(final_polish_steps),
                l2=l2,
                batch_size=final_polish_batch,
                eta0=final_polish_step_scale,
                rng=rng,
            )
        elif mode == "lbfgs":

            theta0 = pack(beta, bias)
            beta, bias, _, _, _ = solve_full_lbfgs(
                X[T_idx], y[T_idx], rho, delta, l2=l2,
                theta0=theta0,
                maxiter=int(final_lbfgs_maxiter),
            )
        elif mode in ("full_gd", "minibatch_gd"):

            polish_batch = None if mode == "full_gd" else final_polish_batch
            beta, bias = gradient_steps_on_T(
                X, y, T_idx, beta, bias, rho, delta,
                steps=int(final_polish_steps),
                l2=l2,
                step_scale=final_polish_step_scale,
                inner_batch_size=polish_batch,
                rng=rng,
                L_est=L_est,
            )
        else:
            raise ValueError("final_polish_mode must be 'rho_switch', 'mixed_auto', 'mixed_lbfgs', 'mixed_adam', 'adam', 'minibatch_decay', 'lbfgs', 'full_gd', 'minibatch_gd', or 'none'.")

        beta, bias = unpack(project_theta_radius(pack(beta, bias), theta_radius))
        if restore_prepolish_if_worse and val_idx_for_restore.size > 0:
            post_polish_val = final_polish_validation_metric(
                X, y, val_idx_for_restore, beta, bias,
                rho, delta, l2=l2, metric=prepolish_validation_metric
            )
            stats.pre_polish_validation_score = float(pre_polish_val)
            stats.post_polish_validation_score = float(post_polish_val)
            stats.prepolish_validation_metric = str(prepolish_validation_metric)
            if post_polish_val > pre_polish_val:
                beta = pre_polish_beta
                bias = pre_polish_bias
                stats.restored_pre_polish = True
            else:
                stats.restored_pre_polish = False

        polish_time = time.perf_counter() - t_polish0
        stats.solve_time += polish_time
        stats.solve_calls += 1

    stats.polish_time = polish_time
    stats.final_polish_mode = final_polish_mode
    stats.final_polish_steps = int(final_polish_steps or 0)


    if background_idx_for_stats.size > 0:
        union_idx = np.union1d(T_idx, background_idx_for_stats)
        stats.background_size = int(background_idx_for_stats.size)
        stats.background_overlap = int(T_idx.size + background_idx_for_stats.size - union_idx.size)
        stats.background_only_size = int(union_idx.size - T_idx.size)
        stats.effective_size = int(union_idx.size)
    else:
        stats.background_size = 0
        stats.background_overlap = 0
        stats.background_only_size = 0
    stats.effective_size = int(T_idx.size)
    stats.effective_ratio = float(stats.effective_size / max(1, N))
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

    obj_full = robust_linreg_objective(X, y, beta, bias, rho, delta, l2=l2)
    stats.total_time = time.perf_counter() - t_total0
    return beta, bias, T_idx, obj_full, stats


def evaluate_regression(X_train, y_train, X_test, y_test, beta, bias, y_scaler, delta: float = 1.0):
    pred_train = predict(X_train, beta, bias)
    pred_test = predict(X_test, beta, bias)

    resid_train = pred_train - y_train
    resid_test = pred_test - y_test

    rmse_train_std = float(np.sqrt(mean_squared_error(y_train, pred_train)))
    rmse_test_std = float(np.sqrt(mean_squared_error(y_test, pred_test)))
    mae_test_std = float(mean_absolute_error(y_test, pred_test))
    r2 = float(r2_score(y_test, pred_test))


    tail_frac_train = float(np.mean(np.abs(resid_train) > delta))
    tail_frac_test = float(np.mean(np.abs(resid_test) > delta))

    y_std = float(y_scaler.scale_[0])
    return {
        "rmse_train_std": rmse_train_std,
        "rmse_test_std": rmse_test_std,
        "mae_test_std": mae_test_std,
        "rmse_test_orig": rmse_test_std * y_std,
        "mae_test_orig": mae_test_std * y_std,
        "r2_test": r2,
        "tail_frac_train": tail_frac_train,
        "tail_frac_test": tail_frac_test,
    }


def _append_result(results, method, rho, obj, beta, bias, eval_dict, stats, N_train, T=None):
    if method not in results:
        results[method] = {
            "rho": [],
            "objective": [],
            "rmse_test_orig": [],
            "rmse_train_std": [],
            "mae_test_orig": [],
            "r2_test": [],
            "tail_frac_train": [],
            "tail_frac_test": [],
            "beta_norm": [],
            "time": [],
            "solve_time": [],
            "score_time": [],
            "select_time": [],
            "polish_time": [],
            "outer_iters": [],
            "T_size": [],
            "T_ratio": [],
            "effective_size": [],
            "effective_ratio": [],
            "background_size": [],
            "background_overlap": [],
            "avg_batch": [],
            "median_trust_ratio": [],
        }

    T_size = 0 if T is None else int(len(T))
    T_ratio = float(T_size / max(1, N_train))
    effective_size = int(getattr(stats, "effective_size", T_size) or T_size)
    effective_ratio = float(getattr(stats, "effective_ratio", effective_size / max(1, N_train)))
    avg_b = float(np.mean(getattr(stats, "batch_sizes", []))) if getattr(stats, "batch_sizes", []) else 0.0
    med_ratio = float(np.median(getattr(stats, "trust_ratios", []))) if getattr(stats, "trust_ratios", []) else 0.0

    r = results[method]
    r["rho"].append(float(rho))
    r["objective"].append(float(obj))
    r["rmse_test_orig"].append(float(eval_dict["rmse_test_orig"]))
    r["rmse_train_std"].append(float(eval_dict["rmse_train_std"]))
    r["mae_test_orig"].append(float(eval_dict["mae_test_orig"]))
    r["r2_test"].append(float(eval_dict["r2_test"]))
    r["tail_frac_train"].append(float(eval_dict.get("tail_frac_train", 0.0)))
    r["tail_frac_test"].append(float(eval_dict.get("tail_frac_test", 0.0)))
    r["beta_norm"].append(float(np.linalg.norm(beta)))
    r["time"].append(float(getattr(stats, "total_time", 0.0)))
    r["solve_time"].append(float(getattr(stats, "solve_time", 0.0)))
    r["score_time"].append(float(getattr(stats, "score_time", 0.0)))
    r["select_time"].append(float(getattr(stats, "select_time", 0.0)))
    r["polish_time"].append(float(getattr(stats, "polish_time", 0.0)))
    r["outer_iters"].append(float(getattr(stats, "outer_iters", 0)))
    r["T_size"].append(float(T_size))
    r["T_ratio"].append(T_ratio)
    r["effective_size"].append(float(effective_size))
    r["effective_ratio"].append(effective_ratio)
    r["background_size"].append(float(getattr(stats, "background_size", 0)))
    r["background_overlap"].append(float(getattr(stats, "background_overlap", 0)))
    r["avg_batch"].append(avg_b)
    r["median_trust_ratio"].append(med_ratio)


def _plot_metric(results, methods, metric_key, ylabel, title, output_dir, filename,
                 logx=True, logy=False, show_plots=True):
    plt.figure(figsize=(8.5, 5.0))
    for method in methods:
        if method not in results or metric_key not in results[method]:
            continue
        xs = np.asarray(results[method]["rho"], dtype=float)
        ys = np.asarray(results[method][metric_key], dtype=float)
        if xs.size == 0:
            continue
        order = np.argsort(xs)
        plt.plot(xs[order], ys[order], marker="o", linewidth=2, label=method)

    if logx:
        plt.xscale("log")
    if logy:
        plt.yscale("log")
    plt.xlabel("rho")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, which="both", linestyle="--", alpha=0.45)
    plt.legend()
    plt.tight_layout()
    output_path = output_dir / filename
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close()
    return output_path


def _plot_time_breakdown(results, method, output_dir, filename="time_breakdown_projected.png", show_plots=True):
    if method not in results:
        return None
    r = results[method]
    xs = np.asarray(r["rho"], dtype=float)
    order = np.argsort(xs)
    xs = xs[order]
    solve = np.asarray(r["solve_time"], dtype=float)[order]
    score = np.asarray(r["score_time"], dtype=float)[order]
    select = np.asarray(r["select_time"], dtype=float)[order]
    polish = np.asarray(r["polish_time"], dtype=float)[order]

    plt.figure(figsize=(8.5, 5.0))
    plt.plot(xs, solve, marker="o", linewidth=2, label="solve + inner updates")
    plt.plot(xs, score, marker="o", linewidth=2, label="score/slack scan")
    plt.plot(xs, select, marker="o", linewidth=2, label="selection")
    plt.plot(xs, polish, marker="o", linewidth=2, label="final polish")
    plt.xscale("log")
    plt.xlabel("rho")
    plt.ylabel("Time (seconds)")
    plt.title(f"Runtime breakdown: {method}")
    plt.grid(True, which="both", linestyle="--", alpha=0.45)
    plt.legend()
    plt.tight_layout()
    output_path = output_dir / filename
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close()
    return output_path


def make_metric_plots(results, methods, output_dir="dro_linreg_plots", show_plots=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_specs = [
        ("objective", "Objective", "DRO objective vs rho", "objective_vs_rho.png", False),
        ("rmse_test_orig", "Test RMSE (Wh)", "Test RMSE vs rho", "rmse_vs_rho.png", False),
        ("mae_test_orig", "Test MAE (Wh)", "Test MAE vs rho", "mae_vs_rho.png", False),
        ("r2_test", "Test R²", "Test R² vs rho", "r2_vs_rho.png", False),
        ("tail_frac_test", "Test tail fraction |r| > delta", "Test tail fraction vs rho", "tail_frac_vs_rho.png", False),
        ("time", "Runtime (seconds)", "Runtime vs rho", "runtime_vs_rho.png", False),
        ("T_ratio", "Active-set ratio |T|/N", "Active-set compression vs rho", "active_set_ratio_vs_rho.png", False),
        ("effective_ratio", "Effective ratio |T∪U|/N", "Effective compression vs rho", "effective_ratio_vs_rho.png", False),
        ("beta_norm", "||beta||₂", "Parameter norm vs rho", "beta_norm_vs_rho.png", False),
        ("outer_iters", "Outer iterations", "Outer iterations vs rho", "outer_iters_vs_rho.png", False),
        ("avg_batch", "Average selected batch size", "Average batch size vs rho", "avg_batch_vs_rho.png", False),
        ("median_trust_ratio", "Median trust ratio", "Median trust-region ratio vs rho", "median_trust_ratio_vs_rho.png", False),
    ]

    saved = []
    for key, ylabel, title, fname, logy in plot_specs:
        saved.append(_plot_metric(
            results, methods, key, ylabel, title, output_dir, fname,
            logx=True, logy=logy, show_plots=show_plots,
        ))


    proposed = "P2L+Grad+TR-Uniform+NoU-Resid"
    path = _plot_time_breakdown(results, proposed, output_dir, show_plots=show_plots)
    if path is not None:
        saved.append(path)

    print("\nSaved metric plots:")
    for p in saved:
        print(f"  {p}")
    return saved


def _pareto_record(method, family, rho, obj, beta, eval_dict, stats, N_train, compression_ratio, variant=""):
    return {
        "rho": float(rho),
        "method": str(method),
        "family": str(family),
        "variant": str(variant),
        "objective": float(obj),
        "rmse_test_orig": float(eval_dict["rmse_test_orig"]),
        "mae_test_orig": float(eval_dict["mae_test_orig"]),
        "r2_test": float(eval_dict["r2_test"]),
        "tail_frac_test": float(eval_dict.get("tail_frac_test", 0.0)),
        "tail_frac_train": float(eval_dict.get("tail_frac_train", 0.0)),
        "beta_norm": float(np.linalg.norm(beta)),
        "time": float(getattr(stats, "total_time", 0.0)),
        "construct_time": float(getattr(stats, "score_time", 0.0)),
        "solve_time": float(getattr(stats, "solve_time", 0.0)),
        "anchor_time": float(getattr(stats, "anchor_time", 0.0)),
        "layer_time": float(getattr(stats, "layer_time", 0.0)),
        "polish_time": float(getattr(stats, "polish_time", 0.0)),
        "compression_ratio": float(compression_ratio),
        "effective_size": int(getattr(stats, "effective_size", round(compression_ratio * N_train))),
        "outer_iters": int(getattr(stats, "outer_iters", 0)),
        "solver": str(getattr(stats, "used_solver", "")),
    }


def _mark_pareto_frontier(records, x_key="time", y_key="rmse_test_orig"):
    out = [dict(r) for r in records]
    for rho in sorted({r["rho"] for r in out}):
        idxs = [i for i, r in enumerate(out) if np.isclose(r["rho"], rho)]
        for i in idxs:
            xi, yi = out[i][x_key], out[i][y_key]
            dominated = False
            for j in idxs:
                if i == j:
                    continue
                xj, yj = out[j][x_key], out[j][y_key]
                if (xj <= xi and yj <= yi) and (xj < xi or yj < yi):
                    dominated = True
                    break
            out[i]["is_pareto"] = int(not dominated)
    return out


def _write_pareto_csv(records, output_dir, filename="pareto_records.csv"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    if not records:
        return path
    keys = [
        "rho", "method", "family", "variant", "compression_ratio", "effective_size",
        "time", "construct_time", "anchor_time", "layer_time", "solve_time", "polish_time", "objective",
        "rmse_test_orig", "mae_test_orig", "r2_test", "tail_frac_test", "tail_frac_train",
        "beta_norm", "outer_iters", "solver", "is_pareto",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in keys})
    return path


def _plot_pareto_for_rho(records, rho, output_dir, show_plots=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sub = [r for r in records if np.isclose(r["rho"], rho)]
    if not sub:
        return []

    def plot_xy(x_key, y_key, xlabel, ylabel, title, filename, logx=False):
        plt.figure(figsize=(8.5, 5.3))
        methods_here = []
        for r in sub:
            if r["method"] not in methods_here:
                methods_here.append(r["method"])
        for method in methods_here:
            pts = [r for r in sub if r["method"] == method]
            pts = sorted(pts, key=lambda rr: rr[x_key])
            xs = [r[x_key] for r in pts]
            ys = [r[y_key] for r in pts]
            label = method
            if len(pts) > 1:
                plt.plot(xs, ys, marker="o", linewidth=1.8, label=label)
            else:
                plt.scatter(xs, ys, s=70, label=label)

            px = [r[x_key] for r in pts if int(r.get("is_pareto", 0)) == 1]
            py = [r[y_key] for r in pts if int(r.get("is_pareto", 0)) == 1]
            if px:
                plt.scatter(px, py, s=130, facecolors="none", edgecolors="black", linewidths=1.2)
        if logx:
            plt.xscale("log")
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, which="both", linestyle="--", alpha=0.45)
        plt.legend(fontsize=8)
        plt.tight_layout()
        path = output_dir / filename
        plt.savefig(path, dpi=220, bbox_inches="tight")
        if show_plots:
            plt.show()
        plt.close()
        return path

    rho_tag = f"rho_{rho:.3g}".replace(".", "p").replace("-", "m")
    saved = []
    saved.append(plot_xy(
        "time", "rmse_test_orig",
        "End-to-end runtime (seconds)", "Test RMSE (Wh)",
        f"Runtime-RMSE Pareto at rho={rho:.3g}",
        f"pareto_runtime_rmse_{rho_tag}.png", logx=True,
    ))
    saved.append(plot_xy(
        "compression_ratio", "rmse_test_orig",
        "Compression ratio", "Test RMSE (Wh)",
        f"Compression-RMSE tradeoff at rho={rho:.3g}",
        f"pareto_compression_rmse_{rho_tag}.png", logx=False,
    ))
    saved.append(plot_xy(
        "time", "objective",
        "End-to-end runtime (seconds)", "Full-data DRO objective",
        f"Runtime-objective Pareto at rho={rho:.3g}",
        f"pareto_runtime_objective_{rho_tag}.png", logx=True,
    ))
    return saved


def make_pareto_plots(records, output_dir="dro_appliances_huber_pareto_plots", show_plots=False):
    records = _mark_pareto_frontier(records)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = [_write_pareto_csv(records, output_dir)]
    for rho in sorted({r["rho"] for r in records}):
        saved.extend(_plot_pareto_for_rho(records, rho, output_dir, show_plots=show_plots))
    print("\nSaved Pareto records/plots:")
    for p in saved:
        print(f"  {p}")
    return saved, records


def run_pareto_comparison(
    X_train,
    y_train,
    X_test,
    y_test,
    y_scaler,
    rho_values,
    delta,
    l2,
    N_train,
    solver_preference="MOSEK",
    coreset_ratio_grid=(0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60),
    coreset_seed=0,
    run_cvxpy_coresets=True,
    run_adam_coresets=True,
    coreset_adam_steps=2000,
    coreset_adam_batch_size=None,
    coreset_adam_lr=5e-3,
    coreset_adam_lr_decay=0.0,
    run_pafo_grid=True,
):
    records = []

    pafo_configs = [
        {
            "name": "PAFO-fast",
            "background_size": 2048,
            "final_polish_steps": 250,
            "final_polish_batch": 1024,
            "background_batch": 1024,
            "mixed_polish_omega": 0.55,
            "K_inner": 30,
            "inner_batch_size": 2048,
        },
        {
            "name": "PAFO-default",
            "background_size": 4096,
            "final_polish_steps": 400,
            "final_polish_batch": 2048,
            "background_batch": 2048,
            "mixed_polish_omega": 0.60,
            "K_inner": 50,
            "inner_batch_size": 4096,
        },
        {
            "name": "PAFO-accurate",
            "background_size": 8192,
            "final_polish_steps": 800,
            "final_polish_batch": 4096,
            "background_batch": 4096,
            "mixed_polish_omega": 0.50,
            "K_inner": 60,
            "inner_batch_size": 4096,
        },
    ]

    for rho in rho_values:
        rho = float(rho)
        print(f"\n========== Pareto sweep: rho = {rho:.6g} ==========")

        for ratio in coreset_ratio_grid:
            ratio = float(ratio)
            for coreset_kind, name_prefix in [
                ("uniform", "UNISAMP"),
                ("dualcore_huber_paper", "DUALCORE-paper"),
            ]:
                if run_cvxpy_coresets:
                    beta, bias, C, w, obj, st = weighted_coreset_cvxpy_baseline(
                        X_train, y_train,
                        rho=rho, delta=delta,
                        coreset_ratio=ratio,
                        coreset_kind=coreset_kind,
                        seed=coreset_seed,
                        l2=l2,
                        solver_preference=solver_preference,
                        theta_anchor=None,
                    )
                    ev = evaluate_regression(X_train, y_train, X_test, y_test, beta, bias, y_scaler, delta=delta)
                    method = f"{name_prefix}+CVXPy"
                    records.append(_pareto_record(
                        method, name_prefix, rho, obj, beta, ev, st, N_train,
                        compression_ratio=len(C) / max(1, N_train),
                        variant=f"ratio={ratio:.3f}",
                    ))
                    print(
                        f"[{method} ratio={ratio:.3f}] RMSE={ev['rmse_test_orig']:.3f}Wh "
                        f"obj={obj:.6e} time={st.total_time:.3f}s |C|={len(C)}"
                    )

                if run_adam_coresets:
                    beta, bias, C, w, obj, st = weighted_coreset_adam_baseline(
                        X_train, y_train,
                        rho=rho, delta=delta,
                        coreset_ratio=ratio,
                        coreset_kind=coreset_kind,
                        seed=coreset_seed,
                        l2=l2,
                        theta_anchor=None,
                        adam_steps=coreset_adam_steps,
                        adam_batch_size=coreset_adam_batch_size,
                        adam_lr=coreset_adam_lr,
                        adam_lr_decay=coreset_adam_lr_decay,
                    )
                    ev = evaluate_regression(X_train, y_train, X_test, y_test, beta, bias, y_scaler, delta=delta)
                    method = f"{name_prefix}+Adam"
                    records.append(_pareto_record(
                        method, name_prefix, rho, obj, beta, ev, st, N_train,
                        compression_ratio=len(C) / max(1, N_train),
                        variant=f"ratio={ratio:.3f}",
                    ))
                    print(
                        f"[{method} ratio={ratio:.3f}] RMSE={ev['rmse_test_orig']:.3f}Wh "
                        f"obj={obj:.6e} time={st.total_time:.3f}s |C|={len(C)}"
                    )

        if run_pafo_grid:
            for cfg in pafo_configs:
                beta, bias, T, obj, st = p2l_gradient_trust_region_score(
                    X_train, y_train,
                    rho=rho, delta=delta,
                    tau_score=1.0,
                    score_mode="capped_abs_residual",
                    stop_quantile=0.995,
                    stop_rule="max",
                    max_add=N_train,
                    representative_batch_fraction=0.0,
                    warm_start_mode="least_squares",
                    restore_prepolish_if_worse=True,
                    prepolish_validation_size=1024,
                    prepolish_validation_metric="rmse",
                    K_inner=cfg["K_inner"],
                    l2=l2,
                    step_scale=0.6,
                    inner_batch_size=cfg["inner_batch_size"],
                    final_polish_steps=cfg["final_polish_steps"],
                    final_polish_batch=cfg["final_polish_batch"],
                    final_polish_step_scale=0.05,
                    final_polish_mode=cfg.get("final_polish_mode", "rho_switch"),
                    polish_switch_rho=cfg.get("polish_switch_rho", 1e-2),
                    hybrid_validation_size=cfg.get("hybrid_validation_size", 2048),
                    hybrid_validation_metric=cfg.get("hybrid_validation_metric", "huber"),
                    final_lbfgs_maxiter=cfg.get("final_lbfgs_maxiter", 50),
                    final_lbfgs_ftol=1e-9,
                    final_lbfgs_gtol=1e-6,
                    final_adam_lr=0.0012,
                    final_adam_lr_decay=0.0,
                    final_polish_early_stop_every=20,
                    final_polish_early_stop_patience=5,
                    final_polish_early_stop_rel_tol=1e-4,
                    background_size=0,
                    background_batch=cfg["background_batch"],
                    mixed_polish_omega=1.0,
                    use_background_set=False,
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
                    monitor_top_q=384,
                    trust_eta_low=0.25,
                    trust_eta_high=0.75,
                    trust_shrink=0.5,
                    trust_grow=1.5,
                    debug_print=False,
                )
                ev = evaluate_regression(X_train, y_train, X_test, y_test, beta, bias, y_scaler, delta=delta)
                eff_ratio = float(getattr(st, "effective_ratio", len(T) / max(1, N_train)))
                records.append(_pareto_record(
                    cfg["name"], "PAFO-P2L", rho, obj, beta, ev, st, N_train,
                    compression_ratio=eff_ratio,
                    variant=(
                        f"noU,polish={cfg['final_polish_steps']},"
                        f"K={cfg['K_inner']},omega={cfg['mixed_polish_omega']}"
                    ),
                ))
                print(
                    f"[{cfg['name']}] RMSE={ev['rmse_test_orig']:.3f}Wh obj={obj:.6e} "
                    f"time={st.total_time:.3f}s eff={eff_ratio:.3f} "
                    f"selected={getattr(st, 'selected_polish_mode', str(getattr(st, 'final_polish_mode', '?')))}"
                )

    return records

def main():
    X_train, X_test, y_train, y_test, y_train_raw, y_test_raw, y_scaler = load_uci_appliances_energy(
        random_state=0, test_size=0.2, max_samples=None
    )

    N_train, d = X_train.shape
    print("\n===== DRO Linear Regression / UCI Appliances Energy Prediction =====")
    print(f"Clean split before attack: train size={N_train}, Test size={X_test.shape[0]}, d={d}")
    print("Target is standardized during training; RMSE/MAE are also reported in original Wh units.")
    print("tail_frac is measured in standardized target units: mean(|residual| > delta).")
    print("Active-set criterion: residual appropriateness score, default |r_i| in standardized target units.")

    delta = 1.0
    l2 = 1e-8


    attack_mode = "gaussian_huber_boundary_target"
    gaussian_feature_std = 0.25
    huber_boundary_fraction = 0.10
    huber_attack_strength = None
    random_target_fraction = 0.10
    random_target_std = 1.0
    leverage_fraction = 0.10
    leverage_attack_strength = 1.0
    outlier_fraction = 0.05
    attack_seed = 123

    X_train_clean = X_train.copy()
    y_train_clean = y_train.copy()
    X_train, y_train, attack_info = apply_training_attack_huber_regression(
        X_train, y_train, delta=delta,
        attack_mode=attack_mode,
        gaussian_feature_std=gaussian_feature_std,
        random_target_fraction=random_target_fraction,
        random_target_std=random_target_std,
        huber_boundary_fraction=huber_boundary_fraction,
        huber_attack_strength=huber_attack_strength,
        leverage_fraction=leverage_fraction,
        leverage_attack_strength=leverage_attack_strength,
        outlier_fraction=outlier_fraction,
        seed=attack_seed,
    )
    N_train, d = X_train.shape

    solver_pref = "MOSEK"
    print(f"Clean train size={X_train_clean.shape[0]}, attacked train size={N_train}, Test size={X_test.shape[0]}, d={d}")
    print(
        f"Training attack={attack_info['attack_mode']}; Gaussian feature std={attack_info['gaussian_feature_std']}; "
        f"Huber-boundary target corruptions={attack_info['num_huber_boundary']} "
        f"(strength={attack_info['huber_attack_strength']}); random target corruptions={attack_info['num_random_target']}; "
        f"leverage corruptions={attack_info['num_leverage']}; outliers={attack_info['num_outliers']}; "
        f"seed={attack_info['seed']}"
    )
    print(
        f"Attack reference clean least-squares: RMSE_std={attack_info['ref_rmse_std']:.4f}, "
        f"tail_frac={attack_info['ref_tail_frac']:.3f}"
    )
    print("Evaluation protocol: attacked/corrupted training set -> clean held-out test set.")
    print("PAFO final polish: no added uniform background set U; representative-in-T points disabled; main sweep uses fast T-only Adam polish.")
    print(f"CVXPy solver preference={solver_pref} (fallback handled automatically).")
    rho_values = np.logspace(-4, -1, 7)
    score_mode = "capped_abs_residual"
    tau_score = 1.0
    stop_quantile = 0.995
    max_add = N_train


    coreset_ratio = 0.10
    coreset_seed = 0


    run_solver_free_coreset_adam = True
    coreset_adam_steps = 2000
    coreset_adam_batch_size = None
    coreset_adam_lr = 5e-3
    coreset_adam_lr_decay = 0.0


    make_plots = True
    show_plots = False
    plot_output_dir = "dro_appliances_huber_metric_plots"


    run_pareto_sweep = True
    pareto_rho_values = [float(rho_values[3]), float(rho_values[4])]
    pareto_coreset_ratio_grid = [0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60]
    pareto_output_dir = "dro_appliances_huber_pareto_plots"

    print(f"rho grid={rho_values}")
    print(f"delta={delta}, score_mode={score_mode}, tau_score={tau_score}, stop_quantile={stop_quantile}")
    print(f"Coreset baselines: ratio={coreset_ratio:.3f}, solver={solver_pref}; DUALCORE-paper includes uniform-anchor solve + huber_coreset layers")
    if run_solver_free_coreset_adam:
        print(
            f"Adam downstream coreset baselines: Adam steps={coreset_adam_steps}, "
            f"batch={coreset_adam_batch_size or 'full'}, lr={coreset_adam_lr}"
        )

    methods = [
        "Full-CVXPy",
        "UNISAMP+CVXPy",
        "DUALCORE-paper+CVXPy",
        "UNISAMP+Adam",
        "DUALCORE-paper+Adam",
        "P2L+CVXPy-Resid",
        "P2L+Grad+TR-Uniform+NoU-Resid",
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
            f"RMSE={ev1['rmse_test_orig']:.3f}Wh R2={ev1['r2_test']:.4f} tail={ev1['tail_frac_test']:.3f} "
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
            f"RMSE={evu['rmse_test_orig']:.3f}Wh R2={evu['r2_test']:.4f} tail={evu['tail_frac_test']:.3f} "
            f"time={stu.total_time:.3f}s (construct={stu.score_time:.3f}s, "
            f"solve={stu.solve_time:.3f}s, solver={getattr(stu, 'used_solver', '?')})"
        )

        beta_c, bias_c, Cc, wc, obj_c, stc = weighted_coreset_cvxpy_baseline(
            X_train, y_train,
            rho=rho, delta=delta,
            coreset_ratio=coreset_ratio,
            coreset_kind="dualcore_huber_paper",
            seed=coreset_seed,
            l2=l2,
            solver_preference=solver_pref,
            theta_anchor=None,
        )
        evc = evaluate_regression(X_train, y_train, X_test, y_test, beta_c, bias_c, y_scaler, delta=delta)
        _append_result(results, "DUALCORE-paper+CVXPy", rho, obj_c, beta_c, bias_c, evc, stc, N_train, T=Cc)
        print(
            f"[DUALCORE-paper+CVXPy] obj={obj_c:.6e} |C|={len(Cc):5d} ({len(Cc)/N_train:.3f}) "
            f"||beta||={np.linalg.norm(beta_c):.3e} "
            f"RMSE={evc['rmse_test_orig']:.3f}Wh R2={evc['r2_test']:.4f} tail={evc['tail_frac_test']:.3f} "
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
                f"RMSE={evua['rmse_test_orig']:.3f}Wh R2={evua['r2_test']:.4f} tail={evua['tail_frac_test']:.3f} "
                f"time={stua.total_time:.3f}s (construct={stua.score_time:.3f}s, "
                f"solve={stua.solve_time:.3f}s, solver={getattr(stua, 'used_solver', '?')}, "
                f"steps={getattr(stua, 'adam_steps', 0)})"
            )

            beta_ca, bias_ca, Cca, wca, obj_ca, stca = weighted_coreset_adam_baseline(
                X_train, y_train,
                rho=rho, delta=delta,
                coreset_ratio=coreset_ratio,
                coreset_kind="dualcore_huber_paper",
                seed=coreset_seed,
                l2=l2,
                theta_anchor=None,
                adam_steps=coreset_adam_steps,
                adam_batch_size=coreset_adam_batch_size,
                adam_lr=coreset_adam_lr,
                adam_lr_decay=coreset_adam_lr_decay,
            )
            evca = evaluate_regression(X_train, y_train, X_test, y_test, beta_ca, bias_ca, y_scaler, delta=delta)
            _append_result(results, "DUALCORE-paper+Adam", rho, obj_ca, beta_ca, bias_ca, evca, stca, N_train, T=Cca)
            print(
                f"[DUALCORE-paper+Adam] obj={obj_ca:.6e} |C|={len(Cca):5d} ({len(Cca)/N_train:.3f}) "
                f"||beta||={np.linalg.norm(beta_ca):.3e} "
                f"RMSE={evca['rmse_test_orig']:.3f}Wh R2={evca['r2_test']:.4f} tail={evca['tail_frac_test']:.3f} "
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
        _append_result(results, "P2L+CVXPy-Resid", rho, obj2, beta2, bias2, ev2, st2, N_train, T=T2)
        print(
            f"[P2L+CVXPy-Resid] obj={obj2:.6e} |T|={len(T2):5d} ({len(T2)/N_train:.3f}) "
            f"||beta||={np.linalg.norm(beta2):.3e} "
            f"RMSE={ev2['rmse_test_orig']:.3f}Wh R2={ev2['r2_test']:.4f} tail={ev2['tail_frac_test']:.3f} "
            f"time={st2.total_time:.3f}s (iters={st2.outer_iters}, solve={st2.solve_time:.3f}s, solver={getattr(st2, 'used_solver', '?')})"
        )

        beta3, bias3, T3, obj3, st3 = p2l_gradient_trust_region_score(
            X_train, y_train,
            rho=rho,
            delta=delta,


            tau_score=tau_score,
            score_mode=score_mode,
            stop_quantile=stop_quantile,
            stop_rule="max",
            max_add=max_add,


            K_inner=30,
            l2=l2,
            step_scale=0.60,
            inner_batch_size=2048,
            representative_batch_fraction=0.0,
            warm_start_mode="least_squares",
            restore_prepolish_if_worse=True,
            prepolish_validation_size=1024,
            prepolish_validation_metric="rmse",


            final_polish_mode="mixed_adam",
            polish_switch_rho=1e9,
            hybrid_validation_size=0,
            hybrid_validation_metric="rmse",

            final_polish_steps=220,
            final_polish_batch=2048,
            final_polish_step_scale=0.03,
            final_adam_lr=0.001,
            final_adam_lr_decay=0.0,
            final_polish_early_stop_every=20,
            final_polish_early_stop_patience=2,
            final_polish_early_stop_rel_tol=1e-4,


            final_lbfgs_maxiter=20,
            final_lbfgs_ftol=1e-9,
            final_lbfgs_gtol=1e-6,


            background_size=0,
            background_batch=2048,
            mixed_polish_omega=1.0,
            use_background_set=False,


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
            monitor_top_q=384,

            trust_eta_low=0.25,
            trust_eta_high=0.75,
            trust_shrink=0.5,
            trust_grow=1.5,

            debug_print=False,
        )
        ev3 = evaluate_regression(X_train, y_train, X_test, y_test, beta3, bias3, y_scaler, delta=delta)
        _append_result(results, "P2L+Grad+TR-Uniform+NoU-Resid", rho, obj3, beta3, bias3, ev3, st3, N_train, T=T3)
        avg_b = float(np.mean(st3.batch_sizes)) if st3.batch_sizes else 0.0
        med_ratio = float(np.median(st3.trust_ratios)) if st3.trust_ratios else 0.0
        eff_size = getattr(st3, "effective_size", len(T3)) or len(T3)
        eff_ratio = getattr(st3, "effective_ratio", eff_size / N_train)
        bg_size = getattr(st3, "background_size", 0)
        bg_overlap = getattr(st3, "background_overlap", 0)
        bg_only = getattr(st3, "background_only_size", 0)
        print(
            f"[P2L+Grad+TR-Uniform+NoU-Resid] obj={obj3:.6e} "
            f"|T|={len(T3):5d} ({len(T3)/N_train:.3f}) "
            f"|U|={bg_size:5d} overlap={bg_overlap:5d} U-only={bg_only:5d} "
            f"|T∪U|={eff_size:5d} ({eff_ratio:.3f}) "
            f"||beta||={np.linalg.norm(beta3):.3e} "
            f"RMSE={ev3['rmse_test_orig']:.3f}Wh R2={ev3['r2_test']:.4f} tail={ev3['tail_frac_test']:.3f} "
            f"time={st3.total_time:.3f}s "
            f"(iters={st3.outer_iters}, avg_b={avg_b:.1f}, med_ratio={med_ratio:.2f}, "
            f"score_time={st3.score_time:.3f}s, solve={st3.solve_time:.3f}s, "
            f"polish={getattr(st3, 'polish_time', 0.0):.3f}s, "
            f"selected={getattr(st3, 'selected_polish_mode', str(getattr(st3, 'final_polish_mode', '?')))}, "
            f"restored_pre={getattr(st3, 'restored_pre_polish', False)} )"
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
