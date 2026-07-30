from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import cvxpy as cp
import numpy as np
from sklearn.cluster import KMeans


@dataclass
class MROClusterResult:
    centers: np.ndarray
    weights: np.ndarray
    labels: np.ndarray | None
    inertia: float
    distortion: float
    n_original: int
    k: int
    cluster_time: float
    seed: int | None
    representation: str


@dataclass(frozen=True)
class MRODistortionResult:
    eta_p: float
    eta_root: float
    p: float
    n: int
    k: int
    dim: int
    max_cluster_radius: float
    mean_cluster_radius: float
    weighted: bool


@dataclass(frozen=True)
class EKRadiusConfig:
    beta: float
    p: float
    dim: int
    c1: float
    c2: float
    large_radius_tail_exponent: float
    theorem_reference: str
    constants_provenance: str
    constants_theorem_valid: bool
    radius_cap: float | None = None
    strict_theorem_mode: bool = True


@dataclass(frozen=True)
class EKRadiusResult:
    epsilon_base: float
    beta: float
    p: float
    dim: int
    exponent_small_radius: float
    exponent_large_radius: float
    c1: float
    c2: float
    log_term: float
    regime: Literal["small_radius", "large_radius"]
    theorem_reference: str
    constants_provenance: str
    constants_theorem_valid: bool
    certificate_status: Literal[
        "theorem_valid",
        "computed_but_constants_not_validated",
        "invalid_config",
    ]


@dataclass(frozen=True)
class MROEKCertificateConfig:
    p: float
    beta: float
    radius_parameterization: Literal["epsilon", "rho_powered"]
    strict_theorem_mode: bool


@dataclass(frozen=True)
class MROEKCertificateResult:
    epsilon_base_ek: float
    eta_p: float
    eta_root: float
    epsilon_mro_cert: float
    rho_mro_cert: float
    p: float
    beta: float
    n: int
    k: int
    dim: int
    base_radius_status: str
    constants_provenance: str
    certificate_status: Literal[
        "mro_ek_theorem_valid",
        "mro_ek_computed_but_constants_not_validated",
        "invalid",
    ]


@dataclass
class MROStats:
    total_time: float = 0.0
    construct_time: float = 0.0
    solve_time: float = 0.0
    solve_calls: int = 1
    solver: str = ""
    cvxpy_status: str = ""
    inertia: float = 0.0
    distortion: float = 0.0
    eta_p: float = math.nan
    eta_root: float = math.nan
    mro_k: int = 0
    mro_k_ratio: float = 0.0
    mro_representation: str = ""
    epsilon_base_ek: float = math.nan
    epsilon_mro_cert: float = math.nan
    rho_mro_cert: float = math.nan
    mro_certificate_status: str = ""
    mro_constants_provenance: str = ""
    mro_ek_regime: str = ""


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if weights.size == 0:
        raise ValueError("weights must be non-empty")
    if np.any(weights < -1e-15):
        raise ValueError("weights must be non-negative")
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("weights must have positive finite sum")
    weights = weights / total
    if not np.all(weights >= -1e-12):
        raise ValueError("normalized weights must be non-negative")
    if abs(float(np.sum(weights)) - 1.0) > 1e-10:
        raise ValueError("normalized weights must sum to one")
    return weights


def _try_cvxpy_solve(prob: cp.Problem, solver_preference: str = "MOSEK") -> str:
    candidates = []
    if solver_preference:
        candidates.append(str(solver_preference).upper())
    candidates.extend(["CLARABEL", "ECOS", "SCS"])
    installed = set(cp.installed_solvers())
    tried: list[str] = []
    for solver in candidates:
        if solver in tried or solver not in installed:
            continue
        tried.append(solver)
        try:
            if solver == "SCS":
                prob.solve(solver=solver, warm_start=False, verbose=False, eps=1e-4, max_iters=20000)
            else:
                prob.solve(solver=solver, warm_start=False, verbose=False)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return solver
        except Exception:
            continue
    raise RuntimeError(f"CVXPy failed for MRO solve. Tried installed solvers: {tried}; status={prob.status}")


def compute_k_from_ratio(n: int, ratio: float) -> int:
    if n <= 0:
        raise ValueError("n must be positive")
    return int(min(n, max(1, round(float(ratio) * n))))


def mro_cluster_data(
    D: np.ndarray,
    K: int,
    *,
    seed: int | None = None,
    deterministic: bool = True,
    exact_if_full: bool = True,
    n_init: int = 10,
    representation: str = "",
) -> MROClusterResult:
    D = np.asarray(D, dtype=np.float64)
    if D.ndim != 2:
        raise ValueError("D must be a two-dimensional array")
    n = int(D.shape[0])
    if n <= 0:
        raise ValueError("D must contain at least one row")
    K = int(K)
    if K <= 0:
        raise ValueError("K must be positive")
    K = min(K, n)
    t0 = time.perf_counter()
    if exact_if_full and K >= n:
        labels = np.arange(n, dtype=int)
        centers = D.copy()
        weights = np.full(n, 1.0 / n, dtype=np.float64)
        elapsed = time.perf_counter() - t0
        return MROClusterResult(
            centers=centers,
            weights=weights,
            labels=labels,
            inertia=0.0,
            distortion=0.0,
            n_original=n,
            k=n,
            cluster_time=elapsed,
            seed=seed,
            representation=representation,
        )
    random_state = seed if deterministic else None
    kmeans = KMeans(n_clusters=K, random_state=random_state, n_init=int(n_init)).fit(D)
    labels = np.asarray(kmeans.labels_, dtype=int)
    weights = np.bincount(labels, minlength=K).astype(np.float64) / float(n)
    weights = _normalize_weights(weights)
    inertia = float(kmeans.inertia_)
    elapsed = time.perf_counter() - t0
    return MROClusterResult(
        centers=np.asarray(kmeans.cluster_centers_, dtype=np.float64),
        weights=weights,
        labels=labels,
        inertia=inertia,
        distortion=float(inertia / n),
        n_original=n,
        k=K,
        cluster_time=elapsed,
        seed=seed,
        representation=representation,
    )


def compute_mro_distortion(
    Z: np.ndarray,
    centroids: np.ndarray,
    assignments: np.ndarray,
    p: float,
) -> MRODistortionResult:
    Z = np.asarray(Z, dtype=np.float64)
    centroids = np.asarray(centroids, dtype=np.float64)
    assignments = np.asarray(assignments, dtype=int).reshape(-1)
    p = float(p)
    if p <= 0.0:
        raise ValueError("p must be positive")
    if Z.ndim != 2 or centroids.ndim != 2:
        raise ValueError("Z and centroids must be two-dimensional")
    if Z.shape[0] != assignments.shape[0]:
        raise ValueError("assignments must have one entry per row of Z")
    if Z.shape[1] != centroids.shape[1]:
        raise ValueError("Z and centroids must have matching dimensions")
    diffs = Z - centroids[assignments]
    dists = np.linalg.norm(diffs, ord=2, axis=1)
    eta_p = float(np.mean(dists ** p))
    eta_root = float(eta_p ** (1.0 / p))
    return MRODistortionResult(
        eta_p=eta_p,
        eta_root=eta_root,
        p=p,
        n=int(Z.shape[0]),
        k=int(centroids.shape[0]),
        dim=int(Z.shape[1]),
        max_cluster_radius=float(np.max(dists)) if dists.size else 0.0,
        mean_cluster_radius=float(np.mean(dists)) if dists.size else 0.0,
        weighted=False,
    )


def compute_ek_base_radius(n: int, cfg: EKRadiusConfig) -> EKRadiusResult:
    if n < 1:
        raise ValueError("n must be at least one")
    if not (0.0 < float(cfg.beta) < 1.0):
        raise ValueError("beta must lie in (0, 1)")
    if int(cfg.dim) < 1:
        raise ValueError("dim must be at least one")
    if float(cfg.c1) <= 0.0 or float(cfg.c2) <= 0.0:
        raise ValueError("c1 and c2 must be positive")
    if float(cfg.large_radius_tail_exponent) <= 0.0:
        raise ValueError("large_radius_tail_exponent must be positive")
    if not str(cfg.constants_provenance).strip():
        raise ValueError("constants_provenance must be provided")
    if cfg.strict_theorem_mode and not bool(cfg.constants_theorem_valid):
        raise ValueError("strict theorem mode requires theorem-valid EK constants")
    q_small = max(2.0, float(cfg.dim))
    q_large = float(cfg.large_radius_tail_exponent)
    log_term = float(math.log(float(cfg.c1) / float(cfg.beta)))
    if log_term < 0.0:
        raise ValueError("log(c1 / beta) must be non-negative")
    t = log_term / (float(cfg.c2) * float(n))
    eps_small = float(t ** (1.0 / q_small))
    if eps_small <= 1.0:
        epsilon = eps_small
        regime: Literal["small_radius", "large_radius"] = "small_radius"
    else:
        epsilon = float(t ** (1.0 / q_large))
        regime = "large_radius"
    capped = False
    if cfg.radius_cap is not None:
        epsilon = min(epsilon, float(cfg.radius_cap))
        capped = True
    status = "theorem_valid" if bool(cfg.constants_theorem_valid) and not capped else "computed_but_constants_not_validated"
    return EKRadiusResult(
        epsilon_base=float(epsilon),
        beta=float(cfg.beta),
        p=float(cfg.p),
        dim=int(cfg.dim),
        exponent_small_radius=float(q_small),
        exponent_large_radius=float(q_large),
        c1=float(cfg.c1),
        c2=float(cfg.c2),
        log_term=log_term,
        regime=regime,
        theorem_reference=str(cfg.theorem_reference),
        constants_provenance=str(cfg.constants_provenance),
        constants_theorem_valid=bool(cfg.constants_theorem_valid),
        certificate_status=status,
    )


def compute_mro_ek_certificate(
    n: int,
    distortion: MRODistortionResult,
    ek_radius: EKRadiusResult,
    cfg: MROEKCertificateConfig,
) -> MROEKCertificateResult:
    if cfg.radius_parameterization not in ("epsilon", "rho_powered"):
        raise ValueError("radius_parameterization must be 'epsilon' or 'rho_powered'")
    epsilon_mro = float(ek_radius.epsilon_base + distortion.eta_root)
    rho_mro = epsilon_mro if cfg.radius_parameterization == "epsilon" else float(epsilon_mro ** float(cfg.p))
    if ek_radius.certificate_status == "theorem_valid":
        status = "mro_ek_theorem_valid"
    elif ek_radius.certificate_status == "computed_but_constants_not_validated":
        status = "mro_ek_computed_but_constants_not_validated"
    else:
        status = "invalid"
    return MROEKCertificateResult(
        epsilon_base_ek=float(ek_radius.epsilon_base),
        eta_p=float(distortion.eta_p),
        eta_root=float(distortion.eta_root),
        epsilon_mro_cert=epsilon_mro,
        rho_mro_cert=float(rho_mro),
        p=float(cfg.p),
        beta=float(cfg.beta),
        n=int(n),
        k=int(distortion.k),
        dim=int(distortion.dim),
        base_radius_status=str(ek_radius.certificate_status),
        constants_provenance=str(ek_radius.constants_provenance),
        certificate_status=status,
    )


def signed_feature_representation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y row counts must match")
    return y[:, None] * X


def joint_xy_representation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y row counts must match")
    return np.column_stack([X, y])


def solve_mro_svm_cvxpy(
    Abar: np.ndarray,
    weights: np.ndarray,
    rho: float,
    kappa: float,
    *,
    solver_preference: str = "MOSEK",
    ridge_gamma: float = 0.0,
    w_radius: float | None = None,
    lambda_cap: float | None = None,
    joint_radius: float | None = None,
) -> tuple[np.ndarray, float, float, float, str, str]:
    Abar = np.asarray(Abar, dtype=np.float64)
    weights = _normalize_weights(weights)
    k, d = Abar.shape
    w = cp.Variable(d)
    lam = cp.Variable(nonneg=True)
    s = cp.Variable(k)
    margin = Abar @ w
    constraints = [
        s >= 0,
        s >= 1 - margin,
        s >= 1 + margin - float(kappa) * lam,
        cp.norm(w, 2) <= lam,
    ]
    if w_radius is not None:
        constraints.append(cp.norm(w, 2) <= float(w_radius))
    if lambda_cap is not None:
        constraints.append(lam <= float(lambda_cap))
    if joint_radius is not None:
        constraints.append(cp.norm(cp.hstack([w, lam]), 2) <= float(joint_radius))
    objective = float(rho) * lam + weights @ s
    if ridge_gamma > 0.0:
        objective += 0.5 * float(ridge_gamma) * cp.sum_squares(w)
    prob = cp.Problem(cp.Minimize(objective), constraints)
    t0 = time.perf_counter()
    solver = _try_cvxpy_solve(prob, solver_preference)
    solve_time = time.perf_counter() - t0
    w_val = np.asarray(w.value, dtype=np.float64).reshape(-1)
    lam_val = float(lam.value)
    obj = svm_signed_weighted_objective(Abar, weights, w_val, lam_val, kappa, rho, ridge_gamma=ridge_gamma)
    return w_val, lam_val, obj, solve_time, solver, str(prob.status)


def solve_mro_logistic_cvxpy(
    Abar: np.ndarray,
    weights: np.ndarray,
    rho: float,
    kappa: float,
    *,
    solver_preference: str = "MOSEK",
    ridge_gamma: float = 0.0,
    w_radius: float | None = None,
    lambda_cap: float | None = None,
    joint_radius: float | None = None,
) -> tuple[np.ndarray, float, float, float, str, str]:
    Abar = np.asarray(Abar, dtype=np.float64)
    weights = _normalize_weights(weights)
    k, d = Abar.shape
    w = cp.Variable(d)
    lam = cp.Variable(nonneg=True)
    s = cp.Variable(k)
    margin = Abar @ w
    constraints = [
        s >= cp.logistic(-margin),
        s >= cp.logistic(margin) - float(kappa) * lam,
        cp.norm(w, 2) <= lam,
    ]
    if w_radius is not None:
        constraints.append(cp.norm(w, 2) <= float(w_radius))
    if lambda_cap is not None:
        constraints.append(lam <= float(lambda_cap))
    if joint_radius is not None:
        constraints.append(cp.norm(cp.hstack([w, lam]), 2) <= float(joint_radius))
    objective = float(rho) * lam + weights @ s
    if ridge_gamma > 0.0:
        objective += 0.5 * float(ridge_gamma) * cp.sum_squares(w)
    prob = cp.Problem(cp.Minimize(objective), constraints)
    t0 = time.perf_counter()
    solver = _try_cvxpy_solve(prob, solver_preference)
    solve_time = time.perf_counter() - t0
    w_val = np.asarray(w.value, dtype=np.float64).reshape(-1)
    lam_val = float(lam.value)
    obj = logistic_signed_weighted_objective(Abar, weights, w_val, lam_val, kappa, rho, ridge_gamma=ridge_gamma)
    return w_val, lam_val, obj, solve_time, solver, str(prob.status)


def solve_mro_epsilon_regression_cvxpy(
    Xbar: np.ndarray,
    ybar: np.ndarray,
    weights: np.ndarray,
    rho: float,
    eps_loss: float,
    *,
    solver_preference: str = "MOSEK",
    ridge_gamma: float = 0.0,
    theta_radius: float | None = None,
) -> tuple[np.ndarray, float, float, float, str, str]:
    Xbar = np.asarray(Xbar, dtype=np.float64)
    ybar = np.asarray(ybar, dtype=np.float64).reshape(-1)
    weights = _normalize_weights(weights)
    k, d = Xbar.shape
    beta = cp.Variable(d)
    bias = cp.Variable()
    s = cp.Variable(k)
    resid = Xbar @ beta + bias - ybar
    constraints = [
        s >= 0,
        s >= resid - float(eps_loss),
        s >= -resid - float(eps_loss),
    ]
    if theta_radius is not None:
        constraints.append(cp.norm(cp.hstack([beta, bias]), 2) <= float(theta_radius))
    penalty = float(rho) * cp.norm(cp.hstack([beta, -1.0]), 2)
    objective = weights @ s + penalty
    if ridge_gamma > 0.0:
        objective += 0.5 * float(ridge_gamma) * cp.sum_squares(beta)
    prob = cp.Problem(cp.Minimize(objective), constraints)
    t0 = time.perf_counter()
    solver = _try_cvxpy_solve(prob, solver_preference)
    solve_time = time.perf_counter() - t0
    beta_val = np.asarray(beta.value, dtype=np.float64).reshape(-1)
    bias_val = float(bias.value)
    obj = epsilon_weighted_objective(Xbar, ybar, weights, beta_val, bias_val, rho, eps_loss, ridge_gamma=ridge_gamma)
    return beta_val, bias_val, obj, solve_time, solver, str(prob.status)


def solve_mro_huber_regression_cvxpy(
    Xbar: np.ndarray,
    ybar: np.ndarray,
    weights: np.ndarray,
    rho: float,
    huber_delta: float,
    *,
    solver_preference: str = "MOSEK",
    ridge_gamma: float = 0.0,
    theta_radius: float | None = None,
) -> tuple[np.ndarray, float, float, float, str, str]:
    Xbar = np.asarray(Xbar, dtype=np.float64)
    ybar = np.asarray(ybar, dtype=np.float64).reshape(-1)
    weights = _normalize_weights(weights)
    k, d = Xbar.shape
    beta = cp.Variable(d)
    bias = cp.Variable()
    z = cp.Variable(k)
    resid = Xbar @ beta + bias - ybar
    huber_terms = 0.5 * cp.square(z) + float(huber_delta) * cp.abs(resid - z)
    penalty = float(rho) * float(huber_delta) * cp.norm(cp.hstack([beta, -1.0]), 2)
    objective = weights @ huber_terms + penalty
    if ridge_gamma > 0.0:
        objective += 0.5 * float(ridge_gamma) * cp.sum_squares(beta)
    constraints = []
    if theta_radius is not None:
        constraints.append(cp.norm(cp.hstack([beta, bias]), 2) <= float(theta_radius))
    prob = cp.Problem(cp.Minimize(objective), constraints)
    t0 = time.perf_counter()
    solver = _try_cvxpy_solve(prob, solver_preference)
    solve_time = time.perf_counter() - t0
    beta_val = np.asarray(beta.value, dtype=np.float64).reshape(-1)
    bias_val = float(bias.value)
    obj = huber_weighted_objective(Xbar, ybar, weights, beta_val, bias_val, rho, huber_delta, ridge_gamma=ridge_gamma)
    return beta_val, bias_val, obj, solve_time, solver, str(prob.status)


def svm_signed_weighted_objective(A: np.ndarray, weights: np.ndarray, w: np.ndarray, lam: float, kappa: float, rho: float, ridge_gamma: float = 0.0) -> float:
    margin = np.asarray(A, dtype=np.float64) @ np.asarray(w, dtype=np.float64)
    losses = np.maximum(0.0, np.maximum(1.0 - margin, 1.0 + margin - float(kappa) * float(lam)))
    return float(float(rho) * float(lam) + _normalize_weights(weights) @ losses + 0.5 * float(ridge_gamma) * np.dot(w, w))


def logistic_signed_weighted_objective(A: np.ndarray, weights: np.ndarray, w: np.ndarray, lam: float, kappa: float, rho: float, ridge_gamma: float = 0.0) -> float:
    margin = np.asarray(A, dtype=np.float64) @ np.asarray(w, dtype=np.float64)
    clean = np.logaddexp(0.0, -margin)
    robust = np.logaddexp(0.0, margin) - float(kappa) * float(lam)
    losses = np.maximum(clean, robust)
    return float(float(rho) * float(lam) + _normalize_weights(weights) @ losses + 0.5 * float(ridge_gamma) * np.dot(w, w))


def epsilon_weighted_objective(X: np.ndarray, y: np.ndarray, weights: np.ndarray, beta: np.ndarray, bias: float, rho: float, eps_loss: float, ridge_gamma: float = 0.0) -> float:
    resid = np.asarray(X, dtype=np.float64) @ np.asarray(beta, dtype=np.float64) + float(bias) - np.asarray(y, dtype=np.float64)
    losses = np.maximum(0.0, np.abs(resid) - float(eps_loss))
    radius = math.sqrt(float(np.dot(beta, beta)) + 1.0)
    return float(_normalize_weights(weights) @ losses + float(rho) * radius + 0.5 * float(ridge_gamma) * np.dot(beta, beta))


def huber_weighted_objective(X: np.ndarray, y: np.ndarray, weights: np.ndarray, beta: np.ndarray, bias: float, rho: float, huber_delta: float, ridge_gamma: float = 0.0) -> float:
    resid = np.asarray(X, dtype=np.float64) @ np.asarray(beta, dtype=np.float64) + float(bias) - np.asarray(y, dtype=np.float64)
    abs_r = np.abs(resid)
    delta = float(huber_delta)
    losses = np.where(abs_r <= delta, 0.5 * resid * resid, delta * abs_r - 0.5 * delta * delta)
    radius = math.sqrt(float(np.dot(beta, beta)) + 1.0)
    return float(_normalize_weights(weights) @ losses + float(rho) * delta * radius + 0.5 * float(ridge_gamma) * np.dot(beta, beta))


def maybe_compute_certificate(
    cfg: dict,
    cluster: MROClusterResult,
    representation_matrix: np.ndarray,
) -> tuple[MRODistortionResult, MROEKCertificateResult | None, dict[str, float | str]]:
    cert_cfg = cfg.get("certificate", {}) or {}
    p = float(cert_cfg.get("p", 1.0))
    if cluster.labels is None:
        labels = np.arange(cluster.n_original, dtype=int)
    else:
        labels = cluster.labels
    distortion = compute_mro_distortion(representation_matrix, cluster.centers, labels, p)
    out: dict[str, float | str] = {
        "eta_p": float(distortion.eta_p),
        "eta_root": float(distortion.eta_root),
        "mro_certificate_status": "not_requested",
    }
    if not cert_cfg.get("enabled", False):
        return distortion, None, out
    ek_cfg = cert_cfg.get("ek_radius", {}) or {}
    c1 = ek_cfg.get("c1")
    c2 = ek_cfg.get("c2")
    if c1 is None or c2 is None:
        if bool(cert_cfg.get("fail_if_constants_missing", False)):
            raise ValueError("MRO-EK certificate requested but EK constants c1/c2 are missing.")
        out["mro_certificate_status"] = "invalid_config"
        return distortion, None, out
    ek = compute_ek_base_radius(
        cluster.n_original,
        EKRadiusConfig(
            beta=float(cert_cfg.get("beta", 0.05)),
            p=p,
            dim=int(representation_matrix.shape[1]),
            c1=float(c1),
            c2=float(c2),
            large_radius_tail_exponent=float(ek_cfg.get("large_radius_tail_exponent", 2.0)),
            theorem_reference=str(ek_cfg.get("theorem_reference", "")),
            constants_provenance=str(ek_cfg.get("constants_provenance", "")),
            constants_theorem_valid=bool(ek_cfg.get("constants_theorem_valid", False)),
            radius_cap=ek_cfg.get("radius_cap"),
            strict_theorem_mode=bool(cert_cfg.get("strict_theorem_mode", True)),
        ),
    )
    combined = compute_mro_ek_certificate(
        cluster.n_original,
        distortion,
        ek,
        MROEKCertificateConfig(
            p=p,
            beta=float(cert_cfg.get("beta", 0.05)),
            radius_parameterization=cert_cfg.get("radius_parameterization", "epsilon"),
            strict_theorem_mode=bool(cert_cfg.get("strict_theorem_mode", True)),
        ),
    )
    out.update({
        "epsilon_base_ek": float(combined.epsilon_base_ek),
        "epsilon_mro_cert": float(combined.epsilon_mro_cert),
        "rho_mro_cert": float(combined.rho_mro_cert),
        "mro_certificate_status": combined.certificate_status,
        "mro_constants_provenance": combined.constants_provenance,
        "mro_ek_regime": ek.regime,
    })
    return distortion, combined, out
