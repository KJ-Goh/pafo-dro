from __future__ import annotations

import math
import time

import numpy as np

from .data_protocol import SupportManifest
from .result_schema import CertificateResult, invalid_certificate


GAO_REFERENCE = "Gao Corollary 2, bounded-support T1 route with explicit covering-number constants"


def bounded_support_t1_constant(support: SupportManifest) -> float:
    return float(2.0 * float(support.diameter) ** 2)


def gao_t_from_delta(n: int, delta_eff: float) -> float:
    n = int(n)
    delta_eff = float(delta_eff)
    if n <= 0:
        raise ValueError("n must be positive.")
    if delta_eff <= 1.0 / float(n):
        raise ValueError("Gao confidence requires delta_eff > 1/n.")
    if delta_eff >= 1.0:
        raise ValueError("delta_eff must be below one.")
    return float(-math.log(delta_eff - 1.0 / float(n)))


def log_covering_number(parameter_dimension: int, parameter_radius: float, n: int) -> float:
    q = int(parameter_dimension)
    if q <= 0:
        raise ValueError("parameter_dimension must be positive.")
    if float(parameter_radius) <= 0.0:
        raise ValueError("parameter_radius must be positive.")
    if int(n) <= 0:
        raise ValueError("n must be positive.")
    return float(q * math.log(1.0 + 2.0 * float(parameter_radius) * int(n)))


def gao_bound(
    *,
    name: str,
    empirical_mean: float,
    n: int,
    delta_eff: float,
    support: SupportManifest,
    parameter_dimension: int,
    parameter_radius: float,
    lipschitz_z: float,
    envelope_bound: float,
    event: str,
    cap_probability: bool = False,
) -> CertificateResult:
    start = time.perf_counter()
    try:
        t = gao_t_from_delta(n, delta_eff)
        tau_t1 = bounded_support_t1_constant(support)
        log_cover = log_covering_number(parameter_dimension, parameter_radius, n)
    except ValueError as exc:
        return invalid_certificate(
            name=name,
            event=event,
            theorem_reference=GAO_REFERENCE,
            failure_reason=str(exc),
            computation_time_s=time.perf_counter() - start,
        )
    rho_n = math.sqrt(tau_t1 * (t + log_cover) / float(n))
    kappa_bar = float(envelope_bound)
    residual = (2.0 * kappa_bar + 0.5 * kappa_bar + kappa_bar) / float(n)
    value = float(empirical_mean) + rho_n * float(lipschitz_z) + residual
    if cap_probability:
        value = min(1.0, max(0.0, value))
    return CertificateResult(
        name=name,
        valid=True,
        value=float(value),
        confidence=1.0 - float(delta_eff),
        event=event,
        theorem_reference=GAO_REFERENCE,
        constants={
            "n": int(n),
            "delta_eff": float(delta_eff),
            "t": float(t),
            "tau_T1": float(tau_t1),
            "log_cover": float(log_cover),
            "rho_n": float(rho_n),
            "residual": float(residual),
            "lipschitz_z": float(lipschitz_z),
            "kappa_bar": float(kappa_bar),
            "parameter_dimension": int(parameter_dimension),
            "parameter_radius": float(parameter_radius),
            "support_diameter": float(support.diameter),
        },
        assumptions={
            "bounded_support": True,
            "support_from_manifest_not_certificate_diameter": True,
            "covering_ball_radius_from_domain_manifest": True,
            "lipschitz_regularization_form_only": True,
        },
        warnings=[],
        failure_reason=None,
        computation_time_s=time.perf_counter() - start,
    )
