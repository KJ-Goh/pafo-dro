from __future__ import annotations

import math
import time

import numpy as np

from .data_protocol import SupportManifest
from .result_schema import CertificateResult, TheoremBoundResult, bound_status, invalid_certificate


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


def gao_theorem_bound(
    *,
    method: str,
    task: str,
    theorem_quantity: str,
    subject_model: str,
    empirical_mean: float,
    n: int,
    delta_eff: float,
    support: SupportManifest,
    parameter_dimension: int,
    parameter_radius: float,
    lipschitz_z: float,
    chi_param_bar: float,
    event: str,
    probability: bool = False,
) -> TheoremBoundResult:
    try:
        t = gao_t_from_delta(n, delta_eff)
        tau_t1 = bounded_support_t1_constant(support)
        log_cover = log_covering_number(parameter_dimension, parameter_radius, n)
    except ValueError as exc:
        return TheoremBoundResult(
            method=method,
            task=task,
            theorem_quantity=theorem_quantity,
            subject_model=subject_model,
            status="not_instantiable",
            valid=False,
            value=None,
            uncapped_value=None,
            confidence_failure=float(delta_eff),
            event=event,
            radius=None,
            residual=None,
            constants={},
            assumptions={"confidence_conversion_valid": False},
            solver={},
            warnings=[],
            failure_reason=str(exc),
        )
    rho_n = math.sqrt(tau_t1 * (t + log_cover) / float(n))
    chi_bar = float(chi_param_bar)
    residual = (2.0 * chi_bar + chi_bar) / float(n)
    uncapped = float(empirical_mean) + rho_n * float(lipschitz_z) + residual
    value = float(min(1.0, max(0.0, uncapped))) if probability else float(uncapped)
    return TheoremBoundResult(
        method=method,
        task=task,
        theorem_quantity=theorem_quantity,
        subject_model=subject_model,
        status=bound_status(True, value, probability=probability),
        valid=True,
        value=value,
        uncapped_value=uncapped,
        confidence_failure=float(delta_eff),
        event=event,
        radius=float(rho_n),
        residual=float(residual),
        constants={
            "tau_t1": float(tau_t1),
            "support_diameter": float(support.diameter),
            "parameter_dimension": int(parameter_dimension),
            "parameter_cover_radius": float(parameter_radius),
            "log_covering_number": float(log_cover),
            "confidence_t": float(t),
            "rho_gao": float(rho_n),
            "chi_param_bar": float(chi_bar),
            "residual": float(residual),
            "loss_lipschitz_model_specific": float(lipschitz_z),
            "empirical_mean": float(empirical_mean),
        },
        assumptions={
            "bounded_support": True,
            "support_from_manifest_not_sample": True,
            "covering_number_ball_bound": True,
            "constant_chi_param_envelope": True,
        },
        solver={},
        warnings=["probability bound capped at 1 after storing uncapped value"] if probability and uncapped > 1.0 else [],
        failure_reason=None,
    )


def classification_loss_lipschitz_bound(w_radius: float, feature_radius: float, kappa_label: float) -> float:
    if float(kappa_label) <= 0.0:
        raise ValueError("kappa_label must be positive.")
    return float(max(float(w_radius), 2.0 * float(w_radius) * float(feature_radius) / float(kappa_label)))


def classification_score_parameter_envelope(feature_radius: float, kappa_label: float) -> float:
    return float(math.sqrt(float(feature_radius) ** 2 + float(kappa_label) ** 2))
