from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .data_protocol import SupportManifest
from .result_schema import CertificateResult, invalid_certificate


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
