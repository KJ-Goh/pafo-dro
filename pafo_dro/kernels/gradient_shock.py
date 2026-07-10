from __future__ import annotations

import math

import numpy as np


def _soc_project(theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    if theta.size < 2:
        raise ValueError("SOC vector must contain at least one spatial coordinate and one cone coordinate.")
    w = theta[:-1]
    t = float(theta[-1])
    nw = float(np.linalg.norm(w))
    if nw <= t:
        return theta.copy()
    if nw <= -t:
        return np.zeros_like(theta)
    if nw <= 0.0:
        return np.concatenate([np.zeros_like(w), np.array([max(0.0, t)], dtype=np.float64)])
    alpha = 0.5 * (1.0 + t / nw)
    return np.concatenate([alpha * w, np.array([0.5 * (nw + t)], dtype=np.float64)])


def unconstrained_oracle_residual(full_oracle_grad: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(full_oracle_grad, dtype=np.float64)))


def soc_oracle_residual(
    theta: np.ndarray,
    full_oracle_grad: np.ndarray,
    *,
    feasibility_tol: float = 1e-10,
) -> float:
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    s = np.asarray(full_oracle_grad, dtype=np.float64).reshape(-1)
    if theta.shape != s.shape:
        raise ValueError("theta and full_oracle_grad must have the same shape.")
    if theta.size < 2:
        raise ValueError("SOC residual requires theta=[w, lambda].")
    w = theta[:-1]
    lam = float(theta[-1])
    nw = float(np.linalg.norm(w))
    tol = float(feasibility_tol)
    if lam < -tol or nw > lam + tol:
        raise ValueError("Cannot compute SOC oracle residual at a materially infeasible theta.")
    if nw <= tol and abs(lam) <= tol:
        return float(np.linalg.norm(s - _soc_project(s)))
    if lam - nw > tol:
        return float(np.linalg.norm(s))
    if nw <= tol:
        return float(np.linalg.norm(s))
    u = w / nw
    d = np.concatenate([u, np.array([-1.0], dtype=np.float64)])
    mu = max(0.0, -float(np.dot(s, d)) / 2.0)
    return float(np.linalg.norm(s + mu * d))


def selected_history_shock_bound(G_loss: float, selected_loss_grad: np.ndarray) -> float:
    return float(float(G_loss) + np.linalg.norm(np.asarray(selected_loss_grad, dtype=np.float64)))


def certified_safe_prefix_cap(
    active_size: int,
    violating_remaining_size: int,
    sigma_budget: float,
    shock_bound: float,
    *,
    eps: float = 1e-12,
) -> int:
    active_size = int(active_size)
    remaining = int(violating_remaining_size)
    if active_size <= 0:
        raise ValueError("active_size must be positive; initialization is handled before certification.")
    if remaining <= 0:
        return 0
    sigma = float(sigma_budget)
    H = float(shock_bound)
    if sigma <= 0.0:
        return 0
    if H <= float(eps) or sigma >= H:
        return remaining
    cap = int(math.floor((sigma * active_size) / (H - sigma)))
    return int(max(0, min(cap, remaining)))


def selected_history_worst_case_shock(active_size: int, batch_size: int, shock_bound: float) -> float:
    active_size = int(active_size)
    batch_size = int(batch_size)
    if active_size <= 0 or batch_size <= 0:
        return 0.0
    return float(float(shock_bound) * batch_size / float(active_size + batch_size))


def shock_batch_cap(
    active_size: int,
    remaining_size: int,
    shock_fraction: float,
    max_batch_absolute: int | None = None,
    max_batch_fraction_of_T: float | None = None,
) -> int:
    active_size = int(active_size)
    remaining_size = int(remaining_size)
    if remaining_size <= 0:
        return 0
    if active_size <= 0:
        cap = 1
    else:
        s = float(np.clip(shock_fraction, 1e-12, 1.999999))
        cap = int(math.floor((s / (2.0 - s)) * active_size))
        cap = max(1, cap)
    if max_batch_fraction_of_T is not None and float(max_batch_fraction_of_T) > 0 and active_size > 0:
        cap = min(cap, max(1, int(math.ceil(float(max_batch_fraction_of_T) * active_size))))
    if max_batch_absolute is not None and int(max_batch_absolute) > 0:
        cap = min(cap, int(max_batch_absolute))
    cap = min(cap, remaining_size)
    return max(0, int(cap))


def adaptive_shock_fraction(residual: float, G_loss: float, c_sigma: float, s_min: float, s_max: float) -> float:
    if not np.isfinite(residual):
        return float(np.clip(float(s_max), 1e-12, 1.999999))
    raw = float(c_sigma) * float(residual) / max(float(G_loss), 1e-12)
    return float(np.clip(raw, float(s_min), float(s_max)))


def residual_budget_batch_cap(
    active_size: int,
    G_loss: float,
    sigma_budget: float,
    remaining_size: int,
    shock_clip_eps: float = 1e-12,
) -> int:
    active_size = int(active_size)
    remaining_size = int(remaining_size)
    if active_size <= 0 or remaining_size <= 0:
        return 0
    G_loss = max(float(G_loss), float(shock_clip_eps))
    sigma = float(np.clip(float(sigma_budget), 0.0, (2.0 - float(shock_clip_eps)) * G_loss))
    if sigma <= 0.0:
        return 0
    denom = max(2.0 * G_loss - sigma, float(shock_clip_eps))
    cap = int(math.floor((sigma * active_size) / denom))
    return int(max(0, min(cap, remaining_size)))


def apply_engineering_batch_caps(
    cap: int,
    active_size: int,
    remaining_size: int,
    max_add_remaining: int,
    max_batch_absolute: int | None = None,
    max_batch_fraction_of_T: float | None = None,
) -> int:
    cap = int(max(0, cap))
    cap = min(cap, int(max(0, remaining_size)), int(max(0, max_add_remaining)))
    if max_batch_absolute is not None and int(max_batch_absolute) > 0:
        cap = min(cap, int(max_batch_absolute))
    if max_batch_fraction_of_T is not None and float(max_batch_fraction_of_T) > 0 and int(active_size) > 0:
        cap = min(cap, max(1, int(math.ceil(float(max_batch_fraction_of_T) * int(active_size)))))
    return int(max(0, cap))


def worst_case_stationarity_shock(active_size: int, batch_size: int, G_loss: float) -> float:
    active_size = int(active_size)
    batch_size = int(batch_size)
    if active_size <= 0 or batch_size <= 0:
        return 0.0
    return float((2.0 * float(G_loss) * batch_size) / float(active_size + batch_size))


def stationarity_shock(grads_T: np.ndarray, grads_B: np.ndarray) -> float:
    if grads_T.size == 0 or grads_B.size == 0:
        return 0.0
    g_T = np.mean(grads_T, axis=0)
    g_B = np.mean(grads_B, axis=0)
    b = int(grads_B.shape[0])
    m = int(grads_T.shape[0])
    return float((b / float(m + b)) * np.linalg.norm(g_B - g_T))


def projected_gradient_residual(theta: np.ndarray, grad: np.ndarray, eta: float, project) -> float:
    eta = max(float(eta), 1e-12)
    theta = np.asarray(theta, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64)
    theta_proj = project(theta - eta * grad)
    return float(np.linalg.norm(theta - theta_proj) / eta)
