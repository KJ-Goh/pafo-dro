from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from sklearn.model_selection import train_test_split

from pafo_dro.experiments.runner import rho_values_from_config
from pafo_dro.kernels import load_kernel

from .data_protocol import _fit_box_transform, _load_raw_classification, _load_raw_regression, _split_indices


CAP_SCALES = [1.25, 1.5, 2.0, 3.0, 4.0]
B_MIN = 1.0e-6
LAMBDA_MIN = 1.0e-6
REFERENCE_RADII = [float(2**j) for j in range(0, 11)]
MAX_EXTRA_SCALE_EXPANSIONS = 8
FEASIBILITY_TOL = 1.0e-7


@dataclass(frozen=True)
class DomainManifest:
    task: str
    rho: float
    domain_type: Literal["classification", "regression"]
    chosen_from: Literal["pilot"]
    pilot_split_hash: str
    w_radius: float | None
    lambda_cap: float | None
    theta_radius: float | None
    parameter_dimension: int
    derived_joint_covering_radius: float | None
    explicit_lambda_convention: str | None
    derived_lambda_cap: float | None
    pilot_reference_objective: float | None
    pilot_capped_objective: float | None
    pilot_objective_relative_gap: float | None
    selected_cap_scale: float | None
    reference_radius: float | None
    pilot_boundary_ratio: float | None
    w_boundary_ratio_pilot: float | None
    lambda_boundary_ratio_pilot: float | None
    theta_boundary_ratio_pilot: float | None
    candidate_scales_tested: list[float]
    status: str
    failure_reason: str
    pilot_reference_w_norm: float | None = None
    pilot_reference_lambda: float | None = None
    pilot_reference_theta_norm: float | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    def content_hash(self) -> str:
        payload = json.dumps(self.to_json_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def round_cap_up(value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("cap value must be positive and finite")
    exponent = math.floor(math.log10(value))
    scale = 10.0 ** (exponent - 2)
    return float(math.ceil(value / scale) * scale)


def _hash_indices(indices: np.ndarray) -> str:
    arr = np.asarray(indices, dtype=np.int64).reshape(-1)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _candidate_scales() -> list[float]:
    out = list(CAP_SCALES)
    value = 8.0
    for _ in range(MAX_EXTRA_SCALE_EXPANSIONS):
        out.append(value)
        value *= 2.0
    return out


def _relative_gap(a: float, b: float) -> float:
    return float(abs(float(a) - float(b)) / max(1.0, abs(float(b))))


def _classification_pilot_data(cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, str]:
    dataset_cfg = dict(cfg.get("dataset", {}) or {})
    cert_cfg = dict(cfg.get("certificate_track", {}) or {})
    seed = int(cfg.get("experiment", {}).get("seed", 0))
    X_train_raw, y_train_raw, _X_test_raw, _y_test, source_train_idx, _source_test_idx = _load_raw_classification(str(dataset_cfg["name"]), dataset_cfg)
    max_samples = dataset_cfg.get("max_samples")
    if max_samples is not None and int(max_samples) < X_train_raw.shape[0]:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(X_train_raw.shape[0], size=int(max_samples), replace=False))
        X_train_raw = X_train_raw[keep]
        y_train_raw = y_train_raw[keep]
        source_train_idx = source_train_idx[keep]
    pilot_rel, _cert_rel = _split_indices(X_train_raw.shape[0], float(cert_cfg.get("pilot_fraction", 0.1)), seed + 7919)
    if str(dataset_cfg["name"]) == "mnist_1v7":
        X_pilot = X_train_raw[pilot_rel]
    else:
        transform = _fit_box_transform(
            X_train_raw[pilot_rel],
            None,
            "classification",
            float(cert_cfg.get("clip_quantile", 0.0)),
        )
        X_pilot = transform.transform_features(X_train_raw[pilot_rel])
    return np.asarray(X_pilot, dtype=np.float64), np.asarray(y_train_raw[pilot_rel], dtype=np.float64), _hash_indices(source_train_idx[pilot_rel])


def _regression_pilot_data(cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, str]:
    dataset_cfg = dict(cfg.get("dataset", {}) or {})
    cert_cfg = dict(cfg.get("certificate_track", {}) or {})
    seed = int(cfg.get("experiment", {}).get("seed", 0))
    X, y = _load_raw_regression(str(dataset_cfg["name"]), dataset_cfg)
    max_samples = dataset_cfg.get("max_samples")
    if max_samples is not None and int(max_samples) < X.shape[0]:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(X.shape[0], size=int(max_samples), replace=False))
        X = X[keep]
        y = y[keep]
    all_idx = np.arange(X.shape[0])
    train_idx, _test_idx = train_test_split(all_idx, test_size=dataset_cfg.get("test_size", 0.2), random_state=seed)
    train_idx = np.sort(train_idx)
    pilot_rel, _cert_rel = _split_indices(train_idx.size, float(cert_cfg.get("pilot_fraction", 0.1)), seed + 7919)
    pilot_idx = train_idx[pilot_rel]
    transform = _fit_box_transform(
        X[pilot_idx],
        y[pilot_idx],
        "regression",
        float(cert_cfg.get("clip_quantile", 0.0)),
    )
    return transform.transform_features(X[pilot_idx]), transform.transform_target(y[pilot_idx]), _hash_indices(pilot_idx)


def _failure_manifest(cfg: dict[str, Any], rho: float, domain_type: Literal["classification", "regression"], pilot_hash: str, reason: str) -> DomainManifest:
    model_key = str(cfg["model"]["name"])
    parameter_dimension = int(cfg.get("_pilot_dimension", 0))
    return DomainManifest(
        task=model_key,
        rho=float(rho),
        domain_type=domain_type,
        chosen_from="pilot",
        pilot_split_hash=pilot_hash,
        w_radius=None,
        lambda_cap=None,
        theta_radius=None,
        parameter_dimension=parameter_dimension,
        derived_joint_covering_radius=None,
        explicit_lambda_convention=None,
        derived_lambda_cap=None,
        pilot_reference_objective=None,
        pilot_capped_objective=None,
        pilot_objective_relative_gap=None,
        selected_cap_scale=None,
        reference_radius=None,
        pilot_boundary_ratio=None,
        w_boundary_ratio_pilot=None,
        lambda_boundary_ratio_pilot=None,
        theta_boundary_ratio_pilot=None,
        candidate_scales_tested=[],
        status="unresolved",
        failure_reason=reason,
    )


def calibrate_classification_domain(cfg: dict[str, Any], rho: float) -> DomainManifest:
    model_key = str(cfg["model"]["name"])
    module = load_kernel(model_key)
    Xp, yp, pilot_hash = _classification_pilot_data(cfg)
    cfg["_pilot_dimension"] = int(Xp.shape[1])
    kappa = float(cfg["model"].get("kappa", 0.5))
    solver = str(cfg.get("solver", {}).get("preference", "MOSEK"))
    loose = (1.0 if model_key == "svm" else math.log(2.0)) / max(float(rho), 1.0e-12)
    try:
        w_ref, lam_ref, obj_ref, _stats_ref = module.solve_full_cvxpy(
            Xp, yp, kappa, float(rho),
            solver_preference=solver,
            w_radius=float(loose),
            lambda_cap=float(loose),
        )
    except Exception as exc:
        return _failure_manifest(cfg, rho, "classification", pilot_hash, f"pilot reference solve failed: {type(exc).__name__}: {exc}")
    w_ref_norm = float(np.linalg.norm(w_ref))
    tested: list[float] = []
    for scale in _candidate_scales():
        tested.append(float(scale))
        w_radius = round_cap_up(float(scale) * max(w_ref_norm, B_MIN))
        lambda_cap = round_cap_up(float(scale) * max(float(lam_ref), LAMBDA_MIN))
        try:
            w_cap, lam_cap, obj_cap, _stats_cap = module.solve_full_cvxpy(
                Xp, yp, kappa, float(rho),
                solver_preference=solver,
                w_radius=w_radius,
                lambda_cap=lambda_cap,
            )
        except Exception:
            continue
        if not (np.all(np.isfinite(w_cap)) and np.isfinite(lam_cap) and np.isfinite(obj_cap)):
            continue
        w_ratio = float(np.linalg.norm(w_cap) / max(w_radius, 1.0e-24))
        lam_ratio = float(float(lam_cap) / max(lambda_cap, 1.0e-24))
        gap = _relative_gap(obj_cap, obj_ref)
        feasible = (
            np.linalg.norm(w_cap) <= w_radius + FEASIBILITY_TOL
            and float(lam_cap) >= -FEASIBILITY_TOL
            and float(lam_cap) <= lambda_cap + FEASIBILITY_TOL
            and np.linalg.norm(w_cap) <= float(lam_cap) + FEASIBILITY_TOL
        )
        if feasible and gap <= 1.0e-4 and w_ratio <= 0.9 and lam_ratio <= 0.9:
            return DomainManifest(
                task=model_key,
                rho=float(rho),
                domain_type="classification",
                chosen_from="pilot",
                pilot_split_hash=pilot_hash,
                w_radius=float(w_radius),
                lambda_cap=float(lambda_cap),
                theta_radius=None,
                parameter_dimension=int(Xp.shape[1]),
                derived_joint_covering_radius=float(math.sqrt(w_radius * w_radius + lambda_cap * lambda_cap)),
                explicit_lambda_convention=None,
                derived_lambda_cap=None,
                pilot_reference_objective=float(obj_ref),
                pilot_capped_objective=float(obj_cap),
                pilot_objective_relative_gap=float(gap),
                selected_cap_scale=float(scale),
                reference_radius=float(loose),
                pilot_boundary_ratio=float(max(w_ratio, lam_ratio)),
                w_boundary_ratio_pilot=float(w_ratio),
                lambda_boundary_ratio_pilot=float(lam_ratio),
                theta_boundary_ratio_pilot=None,
                candidate_scales_tested=tested,
                status="valid",
                failure_reason="",
                pilot_reference_w_norm=w_ref_norm,
                pilot_reference_lambda=float(lam_ref),
            )
    return _failure_manifest(cfg, rho, "classification", pilot_hash, "no classification cap scale preserved pilot objective with boundary slack")


def calibrate_regression_domain(cfg: dict[str, Any], rho: float) -> DomainManifest:
    model_key = str(cfg["model"]["name"])
    module = load_kernel(model_key)
    Xp, yp, pilot_hash = _regression_pilot_data(cfg)
    cfg["_pilot_dimension"] = int(Xp.shape[1] + 1)
    delta = float(cfg["model"].get("delta", cfg["model"].get("epsilon", 1.0)))
    l2 = float(cfg["model"].get("l2", 1.0e-8))
    solver = str(cfg.get("solver", {}).get("preference", "MOSEK"))
    previous_obj: float | None = None
    reference = None
    for radius in REFERENCE_RADII:
        try:
            beta, bias, obj, _stats = module.full_robust_regression_cvxpy(
                Xp, yp, float(rho), delta,
                l2=l2,
                solver_preference=solver,
                theta_radius=float(radius),
            )
        except Exception:
            previous_obj = None
            continue
        theta_norm = float(np.linalg.norm(np.r_[beta, bias]))
        stable = previous_obj is not None and abs(float(obj) - float(previous_obj)) / max(1.0, abs(float(obj))) <= 1.0e-6
        slack = theta_norm / max(float(radius), 1.0e-24) <= 0.5
        if stable and slack:
            reference = (np.asarray(beta, dtype=np.float64), float(bias), float(obj), float(radius), theta_norm)
            break
        previous_obj = float(obj)
    if reference is None:
        return _failure_manifest(cfg, rho, "regression", pilot_hash, "regression reference radius did not stabilize")
    beta_ref, bias_ref, obj_ref, reference_radius, theta_ref_norm = reference
    tested: list[float] = []
    for scale in _candidate_scales():
        tested.append(float(scale))
        theta_radius = round_cap_up(float(scale) * max(theta_ref_norm, B_MIN))
        try:
            beta_cap, bias_cap, obj_cap, _stats_cap = module.full_robust_regression_cvxpy(
                Xp, yp, float(rho), delta,
                l2=l2,
                solver_preference=solver,
                theta_radius=theta_radius,
            )
        except Exception:
            continue
        theta_norm = float(np.linalg.norm(np.r_[beta_cap, bias_cap]))
        ratio = float(theta_norm / max(theta_radius, 1.0e-24))
        gap = _relative_gap(obj_cap, obj_ref)
        if np.isfinite(obj_cap) and gap <= 1.0e-4 and ratio <= 0.9:
            derived_lambda_cap = float(math.sqrt(theta_radius * theta_radius + 1.0))
            if model_key == "huber_regression":
                convention = "lambda_ge_sqrt_beta_norm_plus_one_objective_rho_delta_lambda"
            else:
                convention = "lambda_ge_sqrt_beta_norm_plus_one_objective_rho_lambda"
            return DomainManifest(
                task=model_key,
                rho=float(rho),
                domain_type="regression",
                chosen_from="pilot",
                pilot_split_hash=pilot_hash,
                w_radius=None,
                lambda_cap=None,
                theta_radius=float(theta_radius),
                parameter_dimension=int(Xp.shape[1] + 1),
                derived_joint_covering_radius=None,
                explicit_lambda_convention=convention,
                derived_lambda_cap=derived_lambda_cap,
                pilot_reference_objective=float(obj_ref),
                pilot_capped_objective=float(obj_cap),
                pilot_objective_relative_gap=float(gap),
                selected_cap_scale=float(scale),
                reference_radius=float(reference_radius),
                pilot_boundary_ratio=float(ratio),
                w_boundary_ratio_pilot=None,
                lambda_boundary_ratio_pilot=None,
                theta_boundary_ratio_pilot=float(ratio),
                candidate_scales_tested=tested,
                status="valid",
                failure_reason="",
                pilot_reference_theta_norm=float(theta_ref_norm),
            )
    return _failure_manifest(cfg, rho, "regression", pilot_hash, "no regression cap scale preserved pilot objective with boundary slack")


def calibrate_domains_for_config(cfg: dict[str, Any], rho_override: list[float] | None = None) -> dict[float, DomainManifest]:
    model_key = str(cfg["model"]["name"])
    out: dict[float, DomainManifest] = {}
    for rho in rho_values_from_config(cfg, rho_override):
        if model_key in {"svm", "logistic"}:
            manifest = calibrate_classification_domain(dict(cfg), float(rho))
        else:
            manifest = calibrate_regression_domain(dict(cfg), float(rho))
        out[float(rho)] = manifest
    return out
