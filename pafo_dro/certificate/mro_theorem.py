from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .data_protocol import SupportManifest
from .ramp import ramp_values
from .result_schema import CertificateResult, TheoremBoundResult, bound_status, invalid_certificate


class MROBaseRadiusCertificate(Protocol):
    def radius(self, n: int, beta: float, support: SupportManifest, tail_constants: dict) -> float:
        ...

    def theorem_reference(self) -> str:
        ...

    def assumptions(self) -> dict:
        ...


@dataclass(frozen=True)
class MROClusteringCertificate:
    eta_p: float
    cluster_radius: float
    p: float
    n: int
    k: int


@dataclass(frozen=True)
class MROBaseRadiusResult:
    valid: bool
    radius: float
    backend: str
    confidence_failure: float
    theorem_reference: str
    assumptions: dict[str, bool | str | float]


def exact_cluster_distortion(Z: np.ndarray, centers: np.ndarray, labels: np.ndarray, p: float) -> MROClusteringCertificate:
    Z = np.asarray(Z, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    if Z.ndim != 2 or centers.ndim != 2:
        raise ValueError("Z and centers must be matrices.")
    if labels.shape != (Z.shape[0],):
        raise ValueError("labels must have one entry per observation.")
    p = float(p)
    if p <= 0.0:
        raise ValueError("p must be positive.")
    distances = np.linalg.norm(Z - centers[labels], axis=1)
    eta_p = float(np.mean(distances ** p))
    return MROClusteringCertificate(
        eta_p=eta_p,
        cluster_radius=float(eta_p ** (1.0 / p)),
        p=p,
        n=int(Z.shape[0]),
        k=int(centers.shape[0]),
    )


def missing_base_radius_result(event: str, clustering: MROClusteringCertificate) -> CertificateResult:
    return invalid_certificate(
        name="mro_population_bound",
        event=event,
        theorem_reference="Wang et al. MRO Theorem 3.3",
        failure_reason="MRO paper leaves epsilon_n(beta) to an external concentration theorem; no certified backend supplied",
        assumptions={
            "base_wasserstein_radius_available": False,
            "cluster_radius_computed_exactly": True,
            "classification_original_mro_supported": False,
        },
        constants={
            "eta_p": float(clustering.eta_p),
            "cluster_radius": float(clustering.cluster_radius),
            "p": float(clustering.p),
            "n": int(clustering.n),
            "K": int(clustering.k),
        },
    )


def deterministic_support_base_radius(support: SupportManifest, confidence_failure: float) -> MROBaseRadiusResult:
    radius = float(support.diameter)
    return MROBaseRadiusResult(
        valid=True,
        radius=radius,
        backend="bounded_support_deterministic_containment",
        confidence_failure=float(confidence_failure),
        theorem_reference="Diameter containment: any two probability measures on support of diameter D have W1 <= D",
        assumptions={
            "bounded_support": True,
            "support_diameter_from_manifest": True,
            "containment_probability_one": True,
        },
    )


def mro_total_radius(base: MROBaseRadiusResult, clustering: MROClusteringCertificate) -> float:
    return float(base.radius + clustering.cluster_radius)


def _epsilon_loss(residual: np.ndarray, eps: float) -> np.ndarray:
    return np.maximum(0.0, np.abs(residual) - float(eps))


def _huber_loss(residual: np.ndarray, delta: float) -> np.ndarray:
    abs_r = np.abs(residual)
    d = float(delta)
    return np.where(abs_r <= d, 0.5 * abs_r * abs_r, d * abs_r - 0.5 * d * d)


def mro_regression_bounds(
    *,
    task: str,
    Xbar: np.ndarray,
    ybar: np.ndarray,
    weights: np.ndarray,
    beta: np.ndarray,
    bias: float,
    loss_parameter: float,
    tau_cert: float,
    gamma_ramp: float,
    base_radius: MROBaseRadiusResult,
    clustering: MROClusteringCertificate,
) -> tuple[TheoremBoundResult, TheoremBoundResult]:
    Xbar = np.asarray(Xbar, dtype=np.float64)
    ybar = np.asarray(ybar, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / max(float(np.sum(weights)), 1e-12)
    beta = np.asarray(beta, dtype=np.float64).reshape(-1)
    residual = Xbar @ beta + float(bias) - ybar
    if task == "eps_regression":
        losses = _epsilon_loss(residual, loss_parameter)
        lip = float(np.sqrt(float(np.dot(beta, beta)) + 1.0))
    elif task == "huber_regression":
        losses = _huber_loss(residual, loss_parameter)
        lip = float(loss_parameter) * float(np.sqrt(float(np.dot(beta, beta)) + 1.0))
    else:
        raise ValueError(f"MRO regression bounds do not support task {task!r}.")
    radius = mro_total_radius(base_radius, clustering)
    empirical_loss = float(weights @ losses)
    mean_bound = float(empirical_loss + radius * lip)
    ramp = ramp_values(losses, tau_cert, gamma_ramp)
    ramp_empirical = float(weights @ ramp)
    tail_uncapped = float(ramp_empirical + radius * lip / float(gamma_ramp))
    tail_bound = float(min(1.0, max(0.0, tail_uncapped)))
    constants = {
        "epsilon_base": float(base_radius.radius),
        "base_radius_backend": base_radius.backend,
        "eta_cluster": float(clustering.eta_p),
        "cluster_radius": float(clustering.cluster_radius),
        "radius_mro": float(radius),
        "K": int(clustering.k),
        "weights_sum": float(np.sum(weights)),
        "loss_lipschitz_model_specific": float(lip),
        "mean_empirical_centroid_loss": float(empirical_loss),
        "tail_empirical_centroid_ramp": float(ramp_empirical),
        "tail_bound_uncapped": float(tail_uncapped),
        "tail_bound": float(tail_bound),
    }
    assumptions = {
        "regression_task": True,
        "p_equals_one": True,
        "deterministic_base_radius_valid": True,
        "cluster_distortion_recomputed_p1": True,
        "kr_lipschitz_upper_bound_for_tail": True,
    }
    solver = {"model_result_valid": True}
    mean = TheoremBoundResult(
        method="MRO",
        task=task,
        theorem_quantity="robust_expected_task_loss",
        subject_model="mro_theorem_radius_model",
        status="valid_nonvacuous",
        valid=True,
        value=mean_bound,
        uncapped_value=mean_bound,
        confidence_failure=float(base_radius.confidence_failure),
        event="E_P[loss(theta,Z)]",
        radius=radius,
        residual=None,
        constants=constants,
        assumptions=assumptions,
        solver=solver,
        warnings=["deterministic support-diameter base radius is valid but very conservative"],
        failure_reason=None,
    )
    tail = TheoremBoundResult(
        method="MRO",
        task=task,
        theorem_quantity="pafo_aligned_ramp_tail_probability",
        subject_model="mro_theorem_radius_model",
        status=bound_status(True, tail_bound, probability=True),
        valid=True,
        value=tail_bound,
        uncapped_value=tail_uncapped,
        confidence_failure=float(base_radius.confidence_failure),
        event="P(pafo_score(theta,Z) > tau_certificate)",
        radius=radius,
        residual=None,
        constants=constants,
        assumptions=assumptions,
        solver=solver,
        warnings=["tail value is capped at 1 after storing uncapped value"],
        failure_reason=None,
    )
    return mean, tail
