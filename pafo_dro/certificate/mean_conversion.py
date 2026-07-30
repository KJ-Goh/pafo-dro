from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from pafo_dro.certificate.data_protocol import SupportManifest
from pafo_dro.certificate.result_schema import CertificateResult
from pafo_dro.certificate.task_specs import RegressionCertificateSpec


TargetQuantity = Literal["pafo_active_score", "original_task_loss"]


@dataclass(frozen=True)
class GlobalMaximumResult:
    valid: bool
    value: float | None
    backend: str
    exact_for_declared_support: bool
    constants: dict[str, float | int | str | bool | None]
    failure_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class P2LMeanConversionResult:
    valid: bool
    status: str
    task: str
    rho: float | None
    subject_model: str
    target_quantity: TargetQuantity
    confidence_failure: float | None
    source_tail_bound: float | None
    source_tail_bound_uncapped: float | None
    tau_cert: float | None
    target_global_max: float | None
    complement_ceiling: float | None
    mean_bound_raw: float | None
    mean_bound_support_capped: float | None
    support_max_backend: str | None
    constants: dict[str, float | int | str | bool | None]
    assumptions: dict[str, bool | float | str | int | None]
    warnings: list[str]
    failure_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def affine_range_over_box(weights: np.ndarray, bias: float, lower: np.ndarray, upper: np.ndarray) -> tuple[float, float]:
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    if weights.shape != lower.shape or weights.shape != upper.shape:
        raise ValueError("affine box range requires weights, lower, and upper to have the same shape.")
    if not (np.all(np.isfinite(weights)) and np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)) and np.isfinite(bias)):
        raise ValueError("affine box range inputs must be finite.")
    if np.any(upper < lower):
        raise ValueError("support upper bounds must be at least lower bounds.")
    minimum = float(bias + np.sum(np.where(weights >= 0.0, weights * lower, weights * upper)))
    maximum = float(bias + np.sum(np.where(weights >= 0.0, weights * upper, weights * lower)))
    return minimum, maximum


def classification_global_maximum(
    *,
    model_key: str,
    w: np.ndarray,
    lam: float,
    support: SupportManifest,
    kappa_label: float,
    target_quantity: TargetQuantity,
) -> GlobalMaximumResult:
    try:
        if tuple(support.label_values or ()) != (-1.0, 1.0):
            raise ValueError("classification support must declare labels (-1, 1).")
        if float(lam) < -1.0e-9:
            raise ValueError("classification lambda must be nonnegative.")
        q_min, q_max = affine_range_over_box(w, 0.0, support.lower, support.upper)
        q_abs = float(max(abs(q_min), abs(q_max)))
        if model_key == "svm":
            task_max = 1.0 + q_abs
            score_max = max(0.0, 1.0 + q_abs, 1.0 + q_abs - float(kappa_label) * float(lam))
        elif model_key == "logistic":
            task_max = float(np.logaddexp(0.0, q_abs))
            score_max = max(task_max, task_max - float(kappa_label) * float(lam))
        else:
            raise ValueError(f"unsupported classification model {model_key!r}.")
        value = task_max if target_quantity == "original_task_loss" else score_max
        return GlobalMaximumResult(
            valid=True,
            value=float(max(0.0, value)),
            backend="exact_coordinate_box_classification_margin",
            exact_for_declared_support=True,
            constants={
                "q_min": q_min,
                "q_max": q_max,
                "Q": q_abs,
                "lambda": float(lam),
                "kappa_label": float(kappa_label),
                "task_max": float(task_max),
                "score_max": float(score_max),
            },
            failure_reason=None,
        )
    except Exception as exc:
        return GlobalMaximumResult(
            valid=False,
            value=None,
            backend="exact_coordinate_box_classification_margin",
            exact_for_declared_support=False,
            constants={},
            failure_reason=f"{type(exc).__name__}: {exc}",
        )


def regression_global_maximum(
    *,
    spec: RegressionCertificateSpec,
    beta: np.ndarray,
    bias: float,
    support: SupportManifest,
    target_quantity: TargetQuantity,
) -> GlobalMaximumResult:
    try:
        beta = np.asarray(beta, dtype=np.float64).reshape(-1)
        if support.lower.size != beta.size + 1 or support.upper.size != beta.size + 1:
            raise ValueError("regression support must contain feature coordinates followed by target coordinate.")
        x_lower = support.lower[:-1]
        x_upper = support.upper[:-1]
        y_min = float(support.lower[-1])
        y_max = float(support.upper[-1])
        pred_min, pred_max = affine_range_over_box(beta, float(bias), x_lower, x_upper)
        residual_min = float(pred_min - y_max)
        residual_max = float(pred_max - y_min)
        residual_radius = float(max(abs(residual_min), abs(residual_max)))
        value = float(spec.nominal_loss(np.zeros(1), residual_radius, np.zeros((1, 1)), np.zeros(1))[0])
        return GlobalMaximumResult(
            valid=True,
            value=float(max(0.0, value)),
            backend="exact_coordinate_box_regression_residual",
            exact_for_declared_support=True,
            constants={
                "pred_min": pred_min,
                "pred_max": pred_max,
                "target_min": y_min,
                "target_max": y_max,
                "residual_min": residual_min,
                "residual_max": residual_max,
                "residual_radius": residual_radius,
                "active_score_equals_task_loss": True,
            },
            failure_reason=None,
        )
    except Exception as exc:
        return GlobalMaximumResult(
            valid=False,
            value=None,
            backend="exact_coordinate_box_regression_residual",
            exact_for_declared_support=False,
            constants={},
            failure_reason=f"{type(exc).__name__}: {exc}",
        )


def convert_p2l_tail_to_mean(
    *,
    tail_result: CertificateResult,
    target_maximum: GlobalMaximumResult,
    tau_cert: float,
    task: str,
    rho: float | None,
    subject_model: str,
    target_quantity: TargetQuantity,
) -> P2LMeanConversionResult:
    if not tail_result.valid or tail_result.value is None:
        return _invalid_conversion(task, rho, subject_model, target_quantity, tail_result, tau_cert, "source_tail_invalid", "source PAFO tail certificate is invalid")
    if not target_maximum.valid or target_maximum.value is None:
        return _invalid_conversion(task, rho, subject_model, target_quantity, tail_result, tau_cert, "not_instantiable", target_maximum.failure_reason or "global target maximum is invalid")
    B = float(tail_result.value)
    M = float(target_maximum.value)
    tau = float(tau_cert)
    if not np.isfinite(B) or B < -1.0e-10 or B > 1.0 + 1.0e-10:
        return _invalid_conversion(task, rho, subject_model, target_quantity, tail_result, tau_cert, "source_tail_invalid", "source tail bound is outside [0,1]")
    if not np.isfinite(M) or M < -1.0e-10:
        return _invalid_conversion(task, rho, subject_model, target_quantity, tail_result, tau_cert, "not_instantiable", "global target maximum is invalid")
    if not np.isfinite(tau) or tau < -1.0e-10:
        return _invalid_conversion(task, rho, subject_model, target_quantity, tail_result, tau_cert, "assumption_invalid", "tau_cert must be finite and nonnegative")
    B = min(1.0, max(0.0, B))
    M = max(0.0, M)
    tau = max(0.0, tau)
    ceiling = min(tau, M)
    mean_bound = ceiling + (M - ceiling) * B
    mean_bound = float(min(M, max(0.0, mean_bound)))
    status = "valid_nontrivial" if mean_bound < M - 1.0e-10 else "valid_trivial_range_bound"
    return P2LMeanConversionResult(
        valid=True,
        status=status,
        task=task,
        rho=None if rho is None else float(rho),
        subject_model=subject_model,
        target_quantity=target_quantity,
        confidence_failure=None if tail_result.confidence is None else 1.0 - float(tail_result.confidence),
        source_tail_bound=B,
        source_tail_bound_uncapped=None,
        tau_cert=tau,
        target_global_max=M,
        complement_ceiling=ceiling,
        mean_bound_raw=mean_bound,
        mean_bound_support_capped=mean_bound,
        support_max_backend=target_maximum.backend,
        constants=dict(target_maximum.constants),
        assumptions={
            "fixed_deterministic_population_support": True,
            "exact_global_support_maximum_available": True,
            "nonnegative_target_loss": True,
            "task_loss_pointwise_leq_pafo_score": target_quantity == "pafo_active_score" or task in {"eps_regression", "huber_regression", "svm", "logistic"},
        },
        warnings=[],
        failure_reason=None,
    )


def _invalid_conversion(
    task: str,
    rho: float | None,
    subject_model: str,
    target_quantity: TargetQuantity,
    tail_result: CertificateResult,
    tau_cert: float | None,
    status: str,
    reason: str,
) -> P2LMeanConversionResult:
    return P2LMeanConversionResult(
        valid=False,
        status=status,
        task=task,
        rho=None if rho is None else float(rho),
        subject_model=subject_model,
        target_quantity=target_quantity,
        confidence_failure=None if tail_result.confidence is None else 1.0 - float(tail_result.confidence),
        source_tail_bound=tail_result.value,
        source_tail_bound_uncapped=None,
        tau_cert=tau_cert,
        target_global_max=None,
        complement_ceiling=None,
        mean_bound_raw=None,
        mean_bound_support_capped=None,
        support_max_backend=None,
        constants={},
        assumptions={},
        warnings=[],
        failure_reason=reason,
    )


def support_capped_mean(raw_value: float | None, maximum: GlobalMaximumResult) -> tuple[float | None, str, bool | str]:
    if raw_value is None or not maximum.valid or maximum.value is None:
        return None, "not_instantiable", ""
    raw = float(raw_value)
    cap = float(maximum.value)
    if not np.isfinite(raw) or not np.isfinite(cap):
        return None, "not_instantiable", ""
    capped = float(min(max(0.0, raw), max(0.0, cap)))
    status = "valid_nontrivial" if capped < cap - 1.0e-10 else "valid_trivial_range_bound"
    return capped, status, bool(status == "valid_nontrivial")
