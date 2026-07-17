from __future__ import annotations

import math

import numpy as np


def signed_design(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if set(np.unique(y)).difference({-1.0, 1.0}):
        raise ValueError("DRLR-LPADMM requires labels encoded as {-1,+1}.")
    return X * y[:, None]


def psi_values(mu: np.ndarray, b: float) -> np.ndarray:
    mu = np.asarray(mu, dtype=np.float64)
    return np.logaddexp(0.0, -mu) + np.maximum(mu - float(b), 0.0)


def direct_inner_objective(A: np.ndarray, beta: np.ndarray, lam: float, kappa: float) -> float:
    b = float(lam) * float(kappa)
    return float(np.mean(psi_values(np.asarray(A, dtype=np.float64) @ np.asarray(beta, dtype=np.float64), b)))


def robust_objective(A: np.ndarray, beta: np.ndarray, lam: float, kappa: float, rho_w: float) -> float:
    return float(float(rho_w) * float(lam) + direct_inner_objective(A, beta, lam, kappa))


def split_f_value(mu: np.ndarray, b: float) -> float:
    mu = np.asarray(mu, dtype=np.float64)
    n = max(int(mu.size), 1)
    return float(np.sum(np.logaddexp(0.0, -mu) + 0.5 * (mu - float(b))) / n)


def split_p_value(mu: np.ndarray, b: float) -> float:
    mu = np.asarray(mu, dtype=np.float64)
    n = max(int(mu.size), 1)
    return float(0.5 * np.sum(np.abs(mu - float(b))) / n)


def split_objective(mu: np.ndarray, b: float) -> float:
    return split_f_value(mu, b) + split_p_value(mu, b)


def grad_f(mu: np.ndarray) -> np.ndarray:
    mu = np.asarray(mu, dtype=np.float64)
    n = max(int(mu.size), 1)
    return (-1.0 / (1.0 + np.exp(mu)) + 0.5) / float(n)


def lambda_upper_bound(rho_w: float, lambda_track: float | None = None) -> float:
    if float(rho_w) <= 0.0:
        raise ValueError("DRLR-LPADMM requires rho_w > 0.")
    upper = math.log(2.0) / float(rho_w)
    if lambda_track is not None:
        upper = min(upper, float(lambda_track))
    return float(max(0.0, upper))

