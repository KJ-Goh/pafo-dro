from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from pafo_dro.baselines import mro
from pafo_dro.certificate.confidence import ConfidencePlan
from pafo_dro.certificate.capabilities import capability_for_model
from pafo_dro.certificate.data_protocol import CertificateData, load_clean_certificate_classification_data, load_clean_certificate_regression_data
from pafo_dro.certificate.dualcore_theorem import unavailable_dualcore_certificate
from pafo_dro.certificate.domain_calibration import DomainManifest, calibrate_domains_for_config
from pafo_dro.certificate.gao_theorem import (
    classification_loss_lipschitz_bound,
    classification_score_parameter_envelope,
    gao_theorem_bound,
)
from pafo_dro.certificate.mro_theorem import (
    deterministic_support_base_radius,
    exact_cluster_distortion,
    mro_regression_bounds,
)
from pafo_dro.certificate.mean_conversion import (
    classification_global_maximum,
    convert_p2l_tail_to_mean,
    regression_global_maximum,
    support_capped_mean,
)
from pafo_dro.certificate.parameter_domain import parameter_domain_manifest
from pafo_dro.certificate.pafo_bound import p2l_epsilon_bar
from pafo_dro.certificate.ramp import ramp_lipschitz, ramp_values
from pafo_dro.certificate.result_schema import CertificateResult, CertifiedModelResult, TheoremBoundResult, invalid_certificate
from pafo_dro.certificate.task_definition import build_certificate_task_definition
from pafo_dro.certificate.task_specs import RegressionCertificateSpec, spec_from_config
from pafo_dro.kernels import load_kernel
from pafo_dro.models.adapters import (
    _correction_optimizer_kwargs,
    _derive_tau,
    _residual_budget_kwargs,
    _validate_selected_prefix_preferent,
)
from pafo_dro.experiments.runner import rho_values_from_config, normalize_config
from pafo_dro.models import get_model
from pafo_dro.optimization.drlr_lpadmm import DRLRTheoremConfig, solve_drlr_certified, write_upstream_audit
from pafo_dro.optimization.epi_drsvm import EpiDRSVMTheoremConfig, solve_epi_isg, write_upstream_audit as write_epi_upstream_audit


CERTIFICATE_COLUMNS = [
    "track", "task", "dataset", "model", "seed", "rho", "n_pilot", "n_cert", "n_test",
    "domain_manifest_hash", "domain_chosen_from", "pilot_split_hash",
    "w_radius", "theta_radius", "derived_joint_covering_radius", "explicit_lambda_convention",
    "derived_lambda_cap", "pilot_reference_objective", "pilot_capped_objective",
    "pilot_objective_relative_gap", "selected_cap_scale", "pilot_boundary_ratio",
    "certificate_boundary_ratio", "boundary_warning", "boundary_hit", "domain_feasible",
    "domain_failure_reason",
    "support_diameter", "parameter_radius", "lambda_cap", "tau_nominal", "tau_certificate",
    "parameter_dimension", "theta_norm", "parameter_boundary_hit",
    "dualcore_theta_norm", "dualcore_parameter_boundary_hit", "mro_theta_norm", "mro_parameter_boundary_hit",
    "ramp_width", "model_subject", "pafo_valid", "pafo_selected_size", "pafo_bound",
    "pafo_mean_task_bound", "pafo_mean_task_status", "pafo_mean_task_global_max",
    "pafo_mean_task_complement_ceiling", "pafo_mean_score_bound", "pafo_mean_score_status",
    "pafo_mean_score_global_max", "pafo_mean_score_complement_ceiling",
    "pafo_confidence", "pafo_oracle_residual", "pafo_bundle_gap", "canonical_dualcore_size",
    "canonical_dualcore_empirical_full_objective", "canonical_dualcore_time",
    "certified_dualcore_valid", "certified_dualcore_epsilon", "certified_dualcore_confidence",
    "certified_dualcore_required_size", "certified_dualcore_factor", "certified_dualcore_failure_reason",
    "mro_valid", "mro_K", "mro_eta", "mro_cluster_radius", "mro_base_radius", "mro_total_radius",
    "mro_mean_bound", "mro_ramp_bound", "mro_ramp_method", "mro_confidence", "mro_failure_reason",
    "mro_mean_status", "mro_ramp_status", "mro_ramp_uncapped",
    "mro_mean_task_raw", "mro_mean_task_capped", "mro_mean_task_global_max", "mro_mean_task_is_nontrivial",
    "mro_mean_score_raw", "mro_mean_score_capped", "mro_mean_score_global_max", "mro_mean_score_is_nontrivial",
    "mro_time", "gao_valid", "gao_t1_constant", "gao_log_cover", "gao_t", "gao_radius",
    "gao_residual", "gao_mean_bound", "gao_ramp_bound", "gao_confidence", "gao_failure_reason",
    "gao_mean_status", "gao_ramp_status", "gao_ramp_uncapped", "gao_subject",
    "gao_mean_task_raw", "gao_mean_task_capped", "gao_mean_task_global_max", "gao_mean_task_is_nontrivial",
    "gao_mean_score_raw", "gao_mean_score_capped", "gao_mean_score_global_max",
    "gao_mean_score_bound", "gao_mean_score_status", "gao_mean_score_is_nontrivial",
    "drlr_valid", "drlr_status", "drlr_lambda", "drlr_objective_upper", "drlr_objective_lower",
    "drlr_certified_full_gap", "drlr_outer_evaluations", "drlr_inner_iterations",
    "drlr_beta_solves", "drlr_primal_residual", "drlr_dual_residual",
    "drlr_beta_kkt_residual", "drlr_paper_native_inner_theorem_valid",
    "drlr_full_empirical_gap_certificate_valid", "drlr_test_accuracy",
    "drlr_time", "drlr_gao_mean_bound", "drlr_gao_ramp_bound",
    "drlr_gao_mean_status", "drlr_gao_ramp_status", "drlr_gao_ramp_uncapped",
    "epi_valid", "epi_status", "epi_lambda", "epi_objective_upper", "epi_objective_lower",
    "epi_empirical_gap_bound", "epi_generic_rate_bound", "epi_paper_generic_rate_valid",
    "epi_paper_linear_rate_valid", "epi_a_posteriori_empirical_gap_valid",
    "epi_test_accuracy", "epi_time", "epi_gao_mean_bound", "epi_gao_ramp_bound",
    "epi_gao_mean_status", "epi_gao_ramp_status", "epi_gao_ramp_uncapped",
    "test_mean_loss", "test_tail_frequency", "test_ramp_mean", "test_rmse", "pafo_time",
    "test_accuracy", "dualcore_test_accuracy", "mro_test_accuracy", "dualcore_test_rmse", "mro_test_rmse",
    "pafo_beats_dualcore_rmse", "pafo_beats_dualcore_runtime", "pafo_beats_mro_rmse",
    "pafo_beats_mro_runtime", "pafo_beats_dualcore_accuracy", "pafo_beats_mro_accuracy",
    "certificate_compute_time", "warnings", "deviations",
]


def _hp_for_rho(cfg: dict[str, Any], rho: float) -> dict[str, Any]:
    hp = dict(cfg.get("hyperparameters", {}) or {})
    for key, override in (cfg.get("rho_hyperparameters", {}) or {}).items():
        try:
            if np.isclose(float(key), float(rho), rtol=1e-9, atol=1e-12):
                hp.update(override or {})
        except (TypeError, ValueError):
            continue
    return hp


def _apply_rho_overrides(cfg: dict[str, Any], rho: float) -> dict[str, Any]:
    out = dict(cfg)
    cert_cfg = dict(out.get("certificate_track", {}) or {})
    hp = dict(out.get("hyperparameters", {}) or {})
    for key, override in (cert_cfg.get("rho_hyperparameters", {}) or {}).items():
        try:
            if np.isclose(float(key), float(rho), rtol=1e-9, atol=1e-12):
                hp = _deep_update(hp, override or {})
        except (TypeError, ValueError):
            continue
    out["hyperparameters"] = hp
    return out


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def _rmse_with_inverse(transform, y_scaled: np.ndarray, pred_scaled: np.ndarray) -> float:
    y_orig = transform.inverse_target(y_scaled)
    pred_orig = transform.inverse_target(pred_scaled)
    return float(np.sqrt(np.mean((pred_orig - y_orig) ** 2)))


def _regression_eval(spec: RegressionCertificateSpec, data: CertificateData, beta: np.ndarray, bias: float, tau: float, gamma: float) -> dict[str, float]:
    bundle = data.bundle
    pred_test = bundle.X_test @ beta + float(bias)
    losses = spec.nominal_loss(beta, bias, bundle.X_test, bundle.y_test)
    scores = spec.pafo_score(beta, bias, bundle.X_test, bundle.y_test)
    return {
        "test_mean_loss": float(np.mean(losses)),
        "test_tail_frequency": float(np.mean(scores > float(tau))),
        "test_ramp_mean": float(np.mean(ramp_values(scores, tau, gamma))),
        "test_rmse": _rmse_with_inverse(data.transform, bundle.y_test, pred_test),
    }


def _run_pafo_regression(
    cfg: dict[str, Any],
    data: CertificateData,
    spec: RegressionCertificateSpec,
    rho: float,
) -> tuple[np.ndarray, float, np.ndarray, float, Any, float, dict[str, float]]:
    module = load_kernel(spec.model_key)
    hp = _hp_for_rho(cfg, rho)
    _validate_selected_prefix_preferent(hp)
    delta = float(cfg["model"].get("delta", cfg["model"].get("epsilon", 1.0)))
    tau = _derive_tau(hp, hp.get("tau_score", 1.0), task=spec.model_key, delta=delta)
    cert_cfg = cfg.get("certificate_track", {}) or {}
    theta_radius_value = cert_cfg.get("theta_radius", cert_cfg.get("parameter_radius"))
    theta_radius = None if theta_radius_value in (None, "") else float(theta_radius_value)
    start = time.perf_counter()
    beta, bias, selected, objective, stats = module.p2l_gradient_trust_region_score(
        data.bundle.X_train,
        data.bundle.y_train,
        rho=float(rho),
        delta=delta,
        tau_score=tau,
        score_mode=hp.get("score_mode", "abs_residual"),
        stop_quantile=1.0,
        max_add=hp.get("max_add", data.bundle.n_train),
        K_inner=hp.get("K_inner", 30),
        l2=float(cfg["model"].get("l2", 1e-8)),
        step_scale=hp.get("step_scale", 0.8),
        inner_batch_size=hp.get("inner_batch_size", 4096),
        final_polish_mode=hp.get("final_polish_mode", "adam"),
        final_polish_steps=0,
        final_polish_batch=hp.get("final_polish_batch", 2048),
        final_polish_step_scale=hp.get("final_polish_step_scale", 0.05),
        final_adam_lr=hp.get("final_adam_lr", 0.005),
        final_adam_lr_decay=hp.get("final_adam_lr_decay", 0.0),
        final_lbfgs_maxiter=hp.get("final_lbfgs_maxiter", 50),
        final_lbfgs_ftol=hp.get("final_lbfgs_ftol", 1e-9),
        final_lbfgs_gtol=hp.get("final_lbfgs_gtol", 1e-6),
        background_size=0,
        background_batch=0,
        use_background_set=False,
        representative_batch_fraction=0.0,
        warm_start_mode=hp.get("warm_start_mode", "zero"),
        restore_prepolish_if_worse=False,
        prepolish_validation_size=0,
        hybrid_validation_size=0,
        candidate_batch_sizes=(),
        batch_cap_init=hp.get("batch_cap_init", 512),
        max_batch_absolute=hp.get("max_batch_absolute", 2048),
        max_batch_fraction_of_T=hp.get("max_batch_fraction_of_T", 1.0),
        bootstrap_outer_iters=hp.get("bootstrap_outer_iters", 1),
        bootstrap_batch=hp.get("bootstrap_batch", 512),
        bootstrap_min_T=hp.get("bootstrap_min_T", 512),
        monitor_top_q=0,
        pafo_tau_floor=hp.get("pafo_tau_floor", 1e-12),
        pafo_batching=hp.get("pafo_batching", hp.get("batching_mode", "objective_perturbation")),
        shock_fraction=hp.get("shock_fraction", 0.25),
        adaptive_c_sigma=hp.get("adaptive_c_sigma", hp.get("c_sigma", 0.5)),
        adaptive_s_min=hp.get("adaptive_s_min", hp.get("s_min", 0.05)),
        adaptive_s_max=hp.get("adaptive_s_max", hp.get("s_max", 0.5)),
        eta_grow=hp.get("eta_grow", 1.0),
        J_max=hp.get("J_max", hp.get("K_inner", 30)),
        residual_check_every=hp.get("residual_check_every", 1),
        theta_radius=theta_radius,
        **_residual_budget_kwargs(hp),
        **_correction_optimizer_kwargs(hp),
    )
    runtime = float(getattr(stats, "total_time", time.perf_counter() - start))
    evals = _regression_eval(spec, data, beta, bias, tau, float((cfg.get("certificate_track", {}) or {}).get("ramp_width", 0.1)))
    return beta, float(bias), np.asarray(selected, dtype=int), float(objective), stats, runtime, evals


def _invalid_pafo_row(
    *,
    clean_cfg: dict[str, Any],
    data: CertificateData,
    spec: RegressionCertificateSpec,
    rho: float,
    tau_nominal: float,
    tau_certificate: float,
    gamma: float,
    parameter_radius: float,
    lambda_cap: Any,
    reason: str,
    elapsed: float,
    deviations: list[str],
) -> dict[str, Any]:
    dual_cert = unavailable_dualcore_certificate(
        task=spec.model_key,
        event="uniform objective approximation over compact domain",
        reason="DUALCORE proof-constant instantiation was not attempted because PAFO certificate training failed",
    )
    mro_cert = invalid_certificate(
        name="mro_population_bound",
        event="E_P[loss(theta,Z)] and PAFO ramp event",
        theorem_reference="Wang et al. MRO Theorem 3.3",
        failure_reason="MRO comparable bound was not attempted because PAFO certificate training failed",
    )
    gao_cert = invalid_certificate(
        name="gao_mean_loss",
        event="E_P[loss(theta,Z)]",
        theorem_reference="Gao Corollary 2",
        failure_reason="Gao same-model bound was not attempted because PAFO certificate training failed",
    )
    lambda_cap_value = None if lambda_cap in ("", None) else float(lambda_cap)
    domain = parameter_domain_manifest(
        parameter_dimension=data.bundle.d + 1,
        parameter_radius=parameter_radius,
        lambda_cap=lambda_cap_value,
        theta=None,
        chosen_from="pilot",
    )
    return {
        "track": "clean_certificate",
        "task": data.bundle.task,
        "dataset": data.bundle.name,
        "model": spec.model_key,
        "seed": int(clean_cfg["experiment"].get("seed", 0)),
        "rho": float(rho),
        "n_pilot": int(data.pilot_indices.size),
        "n_cert": int(data.bundle.n_train),
        "n_test": int(data.bundle.n_test),
        "support_diameter": float(data.support.diameter),
        "parameter_radius": parameter_radius,
        "lambda_cap": lambda_cap,
        "parameter_dimension": domain.parameter_dimension,
        "theta_norm": "",
        "parameter_boundary_hit": domain.boundary_hit,
        "dualcore_theta_norm": "",
        "dualcore_parameter_boundary_hit": "",
        "mro_theta_norm": "",
        "mro_parameter_boundary_hit": "",
        "tau_nominal": tau_nominal,
        "tau_certificate": tau_certificate,
        "ramp_width": gamma,
        "model_subject": "pafo_model",
        "pafo_valid": False,
        "pafo_selected_size": "",
        "pafo_bound": "",
        "pafo_confidence": "",
        "pafo_oracle_residual": "",
        "pafo_bundle_gap": "",
        "canonical_dualcore_size": "",
        "canonical_dualcore_empirical_full_objective": "",
        "canonical_dualcore_time": "",
        "certified_dualcore_valid": dual_cert.valid,
        "certified_dualcore_epsilon": "",
        "certified_dualcore_confidence": "",
        "certified_dualcore_required_size": "",
        "certified_dualcore_factor": "",
        "certified_dualcore_failure_reason": dual_cert.failure_reason,
        "mro_valid": mro_cert.valid,
        "mro_K": "",
        "mro_eta": "",
        "mro_cluster_radius": "",
        "mro_base_radius": "",
        "mro_total_radius": "",
        "mro_mean_bound": "",
        "mro_ramp_bound": "",
        "mro_ramp_method": "unavailable_pafo_failed",
        "mro_confidence": "",
        "mro_failure_reason": mro_cert.failure_reason,
        "mro_time": "",
        "gao_valid": False,
        "gao_t1_constant": "",
        "gao_log_cover": "",
        "gao_t": "",
        "gao_radius": "",
        "gao_residual": "",
        "gao_mean_bound": "",
        "gao_ramp_bound": "",
        "gao_confidence": "",
        "gao_failure_reason": gao_cert.failure_reason,
        "test_mean_loss": "",
        "test_tail_frequency": "",
        "test_ramp_mean": "",
        "test_rmse": "",
        "pafo_time": "",
        "dualcore_test_rmse": "",
        "mro_test_rmse": "",
        "pafo_beats_dualcore_rmse": False,
        "pafo_beats_dualcore_runtime": False,
        "pafo_beats_mro_rmse": False,
        "pafo_beats_mro_runtime": False,
        "certificate_compute_time": float(elapsed),
        "warnings": reason,
        "deviations": "; ".join(deviations),
    }


def _run_dualcore_empirical(cfg: dict[str, Any], data: CertificateData, spec: RegressionCertificateSpec, rho: float) -> dict[str, float | int]:
    module = load_kernel(spec.model_key)
    hp = _hp_for_rho(cfg, rho)
    delta = float(cfg["model"].get("delta", cfg["model"].get("epsilon", 1.0)))
    cert_cfg = cfg.get("certificate_track", {}) or {}
    theta_radius = None if cert_cfg.get("parameter_radius") in (None, "") else float(cert_cfg["parameter_radius"])
    beta, bias, support, _weights, objective, stats = module.weighted_coreset_cvxpy_baseline(
        data.bundle.X_train,
        data.bundle.y_train,
        rho=float(rho),
        delta=delta,
        coreset_ratio=hp.get("coreset_ratio", 0.10),
        coreset_kind="dualcore_huber_paper" if spec.model_key == "huber_regression" else "dualcore_epsilon_paper",
        seed=int(cfg["experiment"].get("seed", 0)),
        l2=float(cfg["model"].get("l2", 1e-8)),
        solver_preference=cfg["solver"].get("preference", "MOSEK"),
        theta_anchor=None,
        theta_radius=theta_radius,
    )
    pred = data.bundle.X_test @ beta + float(bias)
    return {
        "size": int(len(support)),
        "objective": float(objective),
        "time": float(getattr(stats, "total_time", 0.0)),
        "rmse": _rmse_with_inverse(data.transform, data.bundle.y_test, pred),
        "theta_norm": float(np.linalg.norm(np.r_[beta, bias])),
    }


def _prepare_mro_regression_cluster(cfg: dict[str, Any], data: CertificateData) -> tuple[Any, Any]:
    hp = cfg.get("hyperparameters", {}) or {}
    nested = hp.get("mro", {}) or {}
    ratio = float(nested.get("selected_main_ratio", 0.15))
    k = int(max(1, min(data.bundle.n_train, round(ratio * data.bundle.n_train))))
    Z = mro.joint_xy_representation(data.bundle.X_train, data.bundle.y_train)
    cluster = mro.mro_cluster_data(
        Z,
        k,
        representation="joint_xy",
        seed=int(cfg["experiment"].get("seed", 0)),
        deterministic=bool(nested.get("deterministic_kmeans", True)),
        exact_if_full=bool(nested.get("exact_if_full", True)),
        n_init=int(nested.get("kmeans_n_init", 10)),
    )
    distortion = exact_cluster_distortion(Z, cluster.centers, cluster.labels, p=1.0)
    return cluster, distortion


def _run_mro_empirical(cfg: dict[str, Any], data: CertificateData, spec: RegressionCertificateSpec, rho: float, cluster: Any, distortion: Any) -> tuple[dict[str, float | int], Any]:
    module = load_kernel(spec.model_key)
    delta = float(cfg["model"].get("delta", cfg["model"].get("epsilon", 1.0)))
    cert_cfg = cfg.get("certificate_track", {}) or {}
    theta_radius = None if cert_cfg.get("parameter_radius") in (None, "") else float(cert_cfg["parameter_radius"])
    if spec.model_key == "eps_regression":
        beta, bias, objective, solve_time, _solver, _status = mro.solve_mro_epsilon_regression_cvxpy(
            cluster.centers[:, :-1],
            cluster.centers[:, -1],
            cluster.weights,
            float(rho),
            delta,
            solver_preference=cfg["solver"].get("preference", "MOSEK"),
            ridge_gamma=float(cfg["model"].get("l2", 1e-8)),
            theta_radius=theta_radius,
        )
    else:
        beta, bias, objective, solve_time, _solver, _status = mro.solve_mro_huber_regression_cvxpy(
            cluster.centers[:, :-1],
            cluster.centers[:, -1],
            cluster.weights,
            float(rho),
            delta,
            solver_preference=cfg["solver"].get("preference", "MOSEK"),
            ridge_gamma=float(cfg["model"].get("l2", 1e-8)),
            theta_radius=theta_radius,
        )
    pred = data.bundle.X_test @ beta + float(bias)
    return {
        "K": int(cluster.k),
        "eta": float(distortion.eta_p),
        "cluster_radius": float(distortion.cluster_radius),
        "objective": float(objective),
        "time": float(cluster.cluster_time + solve_time),
        "rmse": _rmse_with_inverse(data.transform, data.bundle.y_test, pred),
        "theta_norm": float(np.linalg.norm(np.r_[beta, bias])),
    }, distortion


def _certified_mro_regression_model(
    cfg: dict[str, Any],
    data: CertificateData,
    spec: RegressionCertificateSpec,
    radius_mro: float,
    cluster: Any,
    parameter_radius: float,
) -> CertifiedModelResult:
    delta = float(cfg["model"].get("delta", cfg["model"].get("epsilon", 1.0)))
    try:
        if spec.model_key == "eps_regression":
            beta, bias, objective, _solve_time, solver, status = mro.solve_mro_epsilon_regression_cvxpy(
                cluster.centers[:, :-1],
                cluster.centers[:, -1],
                cluster.weights,
                float(radius_mro),
                delta,
                solver_preference=cfg["solver"].get("preference", "MOSEK"),
                ridge_gamma=float(cfg["model"].get("l2", 1e-8)),
                theta_radius=float(parameter_radius),
            )
        else:
            beta, bias, objective, _solve_time, solver, status = mro.solve_mro_huber_regression_cvxpy(
                cluster.centers[:, :-1],
                cluster.centers[:, -1],
                cluster.weights,
                float(radius_mro),
                delta,
                solver_preference=cfg["solver"].get("preference", "MOSEK"),
                ridge_gamma=float(cfg["model"].get("l2", 1e-8)),
                theta_radius=float(parameter_radius),
            )
        theta_norm = float(np.linalg.norm(np.r_[beta, bias]))
        feasible = bool(theta_norm <= float(parameter_radius) + 1e-7)
        return CertifiedModelResult(
            valid=feasible,
            method="mro_cvxpy",
            parameters={"beta": np.asarray(beta, dtype=np.float64), "bias": float(bias)},
            objective_reported=float(objective),
            objective_recomputed=float(objective),
            solver_status=f"{solver}:{status}",
            max_constraint_violation=max(0.0, theta_norm - float(parameter_radius)),
            domain_feasible=feasible,
            failure_reason=None if feasible else "MRO regression solution violates compact certificate domain.",
        )
    except Exception as exc:
        return CertifiedModelResult(
            valid=False,
            method="mro_cvxpy",
            parameters=None,
            objective_reported=None,
            objective_recomputed=None,
            solver_status="exception",
            max_constraint_violation=None,
            domain_feasible=False,
            failure_reason=f"{type(exc).__name__}: {exc}",
        )


def _pafo_certificate_result(n: int, selected_size: int, delta_eff: float, certified: bool, stats: Any) -> CertificateResult:
    if not certified:
        return invalid_certificate(
            name="pafo_p2l_tail",
            event="P(pafo_score(theta,Z) > tau_certificate)",
            theorem_reference="P2L selected-prefix tail certificate",
            failure_reason="PAFO did not terminate with exact p2l_stop_satisfied on the certificate sample",
            assumptions={"exact_all_remaining_stop": False, "post_certificate_updates": 0},
        )
    value = p2l_epsilon_bar(int(selected_size), int(n), float(delta_eff))
    return CertificateResult(
        name="pafo_p2l_tail",
        valid=True,
        value=float(value),
        confidence=1.0 - float(delta_eff),
        event="P(pafo_score(theta,Z) > tau_certificate)",
        theorem_reference="P2L selected-prefix tail certificate",
        constants={"n": int(n), "selected_size": int(selected_size), "delta_eff": float(delta_eff)},
        assumptions={
            "exact_all_remaining_stop": True,
            "post_certificate_updates": 0,
            "termination_reason": str(getattr(stats, "termination_reason", "")),
        },
        warnings=[],
        failure_reason=None,
        computation_time_s=0.0,
    )


def _flatten_result(prefix: str, result: CertificateResult, row: dict[str, Any]) -> None:
    row[f"{prefix}_valid"] = bool(result.valid)
    row[f"{prefix}_confidence"] = result.confidence if result.confidence is not None else ""
    row[f"{prefix}_failure_reason"] = result.failure_reason or ""


def _invalid_theorem_bound(
    *,
    method: str,
    task: str,
    theorem_quantity: str,
    subject_model: str,
    status: str,
    event: str,
    reason: str,
    confidence_failure: float | None = None,
    assumptions: dict[str, Any] | None = None,
) -> TheoremBoundResult:
    return TheoremBoundResult(
        method=method,
        task=task,
        theorem_quantity=theorem_quantity,
        subject_model=subject_model,
        status=status,
        valid=False,
        value=None,
        uncapped_value=None,
        confidence_failure=confidence_failure,
        event=event,
        radius=None,
        residual=None,
        constants={},
        assumptions=dict(assumptions or {}),
        solver={},
        warnings=[],
        failure_reason=reason,
    )


def _classification_loss_values(model_key: str, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    margins = y * (X @ w)
    if model_key == "svm":
        return np.maximum(0.0, 1.0 - margins)
    if model_key == "logistic":
        return np.logaddexp(0.0, -margins)
    raise ValueError(f"Unsupported classification model {model_key!r}.")


def _classification_support_with_label_cost(data: CertificateData, kappa_label: float):
    return replace(
        data.support,
        metric_name="l2_plus_discrete_label_mismatch",
        diameter=float(data.support.diameter + float(kappa_label)),
        label_mismatch_cost=float(kappa_label),
        label_values=(-1.0, 1.0),
    )


def _certified_classification_full_model(
    model: Any,
    model_key: str,
    data: CertificateData,
    cfg: dict[str, Any],
    rho: float,
    parameter_radius: float,
    lambda_cap: Any,
) -> CertifiedModelResult:
    try:
        row = model.run_method("full_cvxpy", data.bundle, float(rho), cfg)
        w, lam = _extract_classifier_row(row, model_key)
        lambda_cap_value = None if lambda_cap in ("", None) else float(lambda_cap)
        domain = parameter_domain_manifest(
            parameter_dimension=data.bundle.d,
            parameter_radius=parameter_radius,
            lambda_cap=lambda_cap_value,
            theta=w,
            chosen_from="pilot",
        )
        domain_feasible = bool(domain.theta_norm is not None and domain.theta_norm <= float(parameter_radius) + 1e-7)
        if lambda_cap_value is not None:
            domain_feasible = bool(
                domain_feasible
                and float(lam) >= -1e-7
                and float(lam) <= lambda_cap_value + 1e-7
                and float(domain.theta_norm or 0.0) <= float(lam) + 1e-7
            )
        return CertifiedModelResult(
            valid=domain_feasible,
            method="full_cvxpy",
            parameters={"w": w, "lambda": float(lam)},
            objective_reported=float(row.get("objective", np.nan)),
            objective_recomputed=float(row.get("objective", np.nan)),
            solver_status=str(row.get("cvxpy_status", row.get("solver_status", "unknown"))),
            max_constraint_violation=max(0.0, float(domain.theta_norm or 0.0) - float(parameter_radius)),
            domain_feasible=domain_feasible,
            failure_reason=None if domain_feasible else "Full-CVXPy classification solution violates compact classification certificate domain.",
        )
    except Exception as exc:
        return CertifiedModelResult(
            valid=False,
            method="full_cvxpy",
            parameters=None,
            objective_reported=None,
            objective_recomputed=None,
            solver_status="exception",
            max_constraint_violation=None,
            domain_feasible=False,
            failure_reason=f"{type(exc).__name__}: {exc}",
        )


def _certified_regression_full_model(
    module: Any,
    spec: RegressionCertificateSpec,
    data: CertificateData,
    cfg: dict[str, Any],
    rho: float,
    parameter_radius: float,
) -> CertifiedModelResult:
    delta = float(cfg["model"].get("delta", cfg["model"].get("epsilon", 1.0)))
    try:
        beta, bias, obj, stats = module.full_robust_regression_cvxpy(
            data.bundle.X_train,
            data.bundle.y_train,
            float(rho),
            delta,
            l2=float(cfg["model"].get("l2", 1e-8)),
            solver_preference=cfg["solver"].get("preference", "MOSEK"),
            theta_radius=float(parameter_radius),
        )
        theta = np.r_[beta, bias]
        theta_norm = float(np.linalg.norm(theta))
        feasible = bool(theta_norm <= float(parameter_radius) + 1e-7)
        recomputed = float(module.robust_linreg_objective(
            data.bundle.X_train, data.bundle.y_train, beta, bias, float(rho), delta, l2=float(cfg["model"].get("l2", 1e-8))
        ))
        return CertifiedModelResult(
            valid=feasible,
            method="full_cvxpy",
            parameters={"beta": np.asarray(beta, dtype=np.float64), "bias": float(bias)},
            objective_reported=float(obj),
            objective_recomputed=recomputed,
            solver_status=str(getattr(stats, "cvxpy_status", "unknown")),
            max_constraint_violation=max(0.0, theta_norm - float(parameter_radius)),
            domain_feasible=feasible,
            failure_reason=None if feasible else "Full-CVXPy regression solution violates compact certificate domain.",
        )
    except Exception as exc:
        return CertifiedModelResult(
            valid=False,
            method="full_cvxpy",
            parameters=None,
            objective_reported=None,
            objective_recomputed=None,
            solver_status="exception",
            max_constraint_violation=None,
            domain_feasible=False,
            failure_reason=f"{type(exc).__name__}: {exc}",
        )


def _classification_score(module: Any, model_key: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, kappa: float, hp: dict[str, Any]) -> np.ndarray:
    if model_key == "svm":
        return module.dro_slack_all_with_robust(X, y, w, lam, kappa)
    return module.logistic_active_score_all(X, y, w, lam, kappa, mode=hp.get("logit_score_mode", "slack"))


def _mean_conversion_row_fields(task_conv: Any, score_conv: Any) -> dict[str, Any]:
    return {
        "pafo_mean_task_bound": task_conv.mean_bound_support_capped if task_conv.mean_bound_support_capped is not None else "",
        "pafo_mean_task_status": task_conv.status,
        "pafo_mean_task_global_max": task_conv.target_global_max if task_conv.target_global_max is not None else "",
        "pafo_mean_task_complement_ceiling": task_conv.complement_ceiling if task_conv.complement_ceiling is not None else "",
        "pafo_mean_score_bound": score_conv.mean_bound_support_capped if score_conv.mean_bound_support_capped is not None else "",
        "pafo_mean_score_status": score_conv.status,
        "pafo_mean_score_global_max": score_conv.target_global_max if score_conv.target_global_max is not None else "",
        "pafo_mean_score_complement_ceiling": score_conv.complement_ceiling if score_conv.complement_ceiling is not None else "",
    }


def _support_capped_row_fields(prefix: str, raw_value: Any, maximum: Any) -> dict[str, Any]:
    raw = None if raw_value in ("", None) else float(raw_value)
    capped, status, nontrivial = support_capped_mean(raw, maximum)
    return {
        f"{prefix}_raw": "" if raw is None else raw,
        f"{prefix}_capped": "" if capped is None else capped,
        f"{prefix}_global_max": maximum.value if getattr(maximum, "value", None) is not None else "",
        f"{prefix}_is_nontrivial": nontrivial,
        f"{prefix}_status": status,
    }


def _classification_metric(module: Any, model_key: str, data: CertificateData, w: np.ndarray) -> float:
    if model_key == "svm":
        return float(np.mean(module.predict_linear(data.bundle.X_test, w) == data.bundle.y_test))
    return float(module.accuracy(data.bundle.X_test, data.bundle.y_test, w))


def _extract_classifier_row(row: dict[str, Any], model_key: str) -> tuple[np.ndarray, float]:
    if "_w" in row:
        return np.asarray(row["_w"], dtype=np.float64), float(row.get("lambda", 0.0))
    raise ValueError(f"Internal classification run for {model_key} did not return model parameters.")


def _norm_boundary_hit(theta_norm: Any, parameter_radius: float, tolerance: float = 1e-8) -> bool | str:
    if theta_norm in ("", None):
        return ""
    return bool(float(theta_norm) >= float(parameter_radius) - float(tolerance))


def _with_domain_manifest(cfg: dict[str, Any], manifest: DomainManifest) -> dict[str, Any]:
    out = json.loads(json.dumps(cfg))
    cert_cfg = dict(out.get("certificate_track", {}) or {})
    cert_cfg["domain_manifest_hash"] = manifest.content_hash()
    cert_cfg["domain_chosen_from"] = manifest.chosen_from
    cert_cfg["pilot_split_hash"] = manifest.pilot_split_hash
    if manifest.domain_type == "classification":
        cert_cfg["w_radius"] = manifest.w_radius
        cert_cfg["lambda_cap"] = manifest.lambda_cap
        cert_cfg["parameter_radius"] = manifest.w_radius
    else:
        cert_cfg["theta_radius"] = manifest.theta_radius
        cert_cfg["parameter_radius"] = manifest.theta_radius
        cert_cfg["lambda_cap"] = None
    out["certificate_track"] = cert_cfg
    return out


def _classification_domain_check(w: np.ndarray, lam: float, manifest: DomainManifest, tol: float = 1.0e-7) -> tuple[bool, str, float, bool, bool]:
    if manifest.status != "valid" or manifest.w_radius is None or manifest.lambda_cap is None:
        return False, manifest.failure_reason or "classification domain manifest is not valid", float("nan"), False, False
    w_norm = float(np.linalg.norm(w))
    lam = float(lam)
    w_ratio = w_norm / max(float(manifest.w_radius), 1.0e-24)
    lam_ratio = lam / max(float(manifest.lambda_cap), 1.0e-24)
    ratio = float(max(w_ratio, lam_ratio))
    feasible = (
        w_norm <= float(manifest.w_radius) + tol
        and lam >= -tol
        and lam <= float(manifest.lambda_cap) + tol
        and w_norm <= lam + tol
    )
    reason = "" if feasible else "classification parameter outside frozen pilot-selected domain"
    return feasible, reason, ratio, bool(ratio >= 0.90), bool(ratio >= 0.99)


def _regression_domain_check(beta: np.ndarray, bias: float, manifest: DomainManifest, tol: float = 1.0e-7) -> tuple[bool, str, float, bool, bool]:
    if manifest.status != "valid" or manifest.theta_radius is None:
        return False, manifest.failure_reason or "regression domain manifest is not valid", float("nan"), False, False
    ratio = float(np.linalg.norm(np.r_[beta, float(bias)]) / max(float(manifest.theta_radius), 1.0e-24))
    feasible = bool(ratio <= 1.0 + tol)
    reason = "" if feasible else "regression parameter outside frozen pilot-selected domain"
    return feasible, reason, ratio, bool(ratio >= 0.90), bool(ratio >= 0.99)


def _domain_row_fields(manifest: DomainManifest, certificate_ratio: float, boundary_warning: bool, boundary_hit: bool, feasible: bool, failure_reason: str) -> dict[str, Any]:
    return {
        "domain_manifest_hash": manifest.content_hash(),
        "domain_chosen_from": manifest.chosen_from,
        "pilot_split_hash": manifest.pilot_split_hash,
        "w_radius": manifest.w_radius,
        "theta_radius": manifest.theta_radius,
        "derived_joint_covering_radius": manifest.derived_joint_covering_radius,
        "explicit_lambda_convention": manifest.explicit_lambda_convention,
        "derived_lambda_cap": manifest.derived_lambda_cap,
        "pilot_reference_objective": manifest.pilot_reference_objective,
        "pilot_capped_objective": manifest.pilot_capped_objective,
        "pilot_objective_relative_gap": manifest.pilot_objective_relative_gap,
        "selected_cap_scale": manifest.selected_cap_scale,
        "pilot_boundary_ratio": manifest.pilot_boundary_ratio,
        "certificate_boundary_ratio": certificate_ratio,
        "boundary_warning": boundary_warning,
        "boundary_hit": boundary_hit,
        "domain_feasible": feasible,
        "domain_failure_reason": failure_reason,
    }


def _write_cap_calibration_report(manifests: dict[float, DomainManifest], output_root: Path) -> None:
    reports = output_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "cap_calibration_report.csv"
    fieldnames = [
        "task", "rho", "domain_type", "loose_reference_method", "loose_reference_cap",
        "reference_objective", "reference_parameter_norms", "candidate_scales_tested",
        "selected_scale", "selected_B_w", "selected_Lambda", "selected_B_theta",
        "derived_lambda_cap", "pilot_objective_gap", "pilot_boundary_utilization",
        "status", "failure_reason", "domain_manifest_hash",
    ]
    rows_by_key: dict[tuple[str, float], dict[str, Any]] = {}
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    rows_by_key[(str(row["task"]), float(row["rho"]))] = dict(row)
                except Exception:
                    continue
    new_rows: list[dict[str, Any]] = []
    for manifest in manifests.values():
        if manifest.domain_type == "classification":
            norms = {"w_norm": manifest.pilot_reference_w_norm, "lambda": manifest.pilot_reference_lambda}
            method = "Full-CVXPy pilot DRO with loose analytic B_w/Lambda"
        else:
            norms = {"theta_norm": manifest.pilot_reference_theta_norm}
            method = "Full-CVXPy pilot DRO with expanding theta radius"
        new_rows.append({
            "task": manifest.task,
            "rho": manifest.rho,
            "domain_type": manifest.domain_type,
            "loose_reference_method": method,
            "loose_reference_cap": manifest.reference_radius,
            "reference_objective": manifest.pilot_reference_objective,
            "reference_parameter_norms": json.dumps(norms, sort_keys=True),
            "candidate_scales_tested": json.dumps(manifest.candidate_scales_tested),
            "selected_scale": manifest.selected_cap_scale,
            "selected_B_w": manifest.w_radius,
            "selected_Lambda": manifest.lambda_cap,
            "selected_B_theta": manifest.theta_radius,
            "derived_lambda_cap": manifest.derived_lambda_cap,
            "pilot_objective_gap": manifest.pilot_objective_relative_gap,
            "pilot_boundary_utilization": manifest.pilot_boundary_ratio,
            "status": manifest.status,
            "failure_reason": manifest.failure_reason,
            "domain_manifest_hash": manifest.content_hash(),
        })
    for row in new_rows:
        rows_by_key[(str(row["task"]), float(row["rho"]))] = row
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(rows_by_key.values(), key=lambda r: (str(r["task"]), float(r["rho"]))):
            writer.writerow(row)
    md_path = reports / "cap_calibration_report.md"
    stale_note = (
        "Existing theorem-track rows generated before this calibration used one of the stale domain "
        "families: joint radius 10 with lambda_cap null, old separate cap 10, or regression radius 10. "
        "They should be treated as stale and replaced by reruns using the manifest hashes in the CSV."
    )
    def _fmt(value: Any) -> str:
        if value in (None, ""):
            return ""
        return f"{float(value):.3g}"

    lines = ["# Cap calibration report", "", stale_note, "", "| task | rho | status | selected caps | pilot gap | boundary |", "|---|---:|---|---|---:|---:|"]
    for row in sorted(rows_by_key.values(), key=lambda r: (str(r["task"]), float(r["rho"]))):
        if row.get("domain_type") == "classification":
            caps = f"B_w={row.get('selected_B_w')}, Lambda={row.get('selected_Lambda')}"
        else:
            caps = f"B_theta={row.get('selected_B_theta')}"
        lines.append(
            f"| {row.get('task')} | {float(row.get('rho')):g} | {row.get('status')} | {caps} | "
            f"{_fmt(row.get('pilot_objective_gap'))} | {_fmt(row.get('pilot_boundary_utilization'))} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _float_or_none(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _gap(left: Any, right: Any) -> float | str:
    a = _float_or_none(left)
    b = _float_or_none(right)
    if a is None or b is None:
        return ""
    return float(a - b)


def _bound_status(value: Any, *, probability: bool = False, maximum: Any = None) -> str:
    val = _float_or_none(value)
    if val is None:
        return "not_instantiable"
    if probability:
        return "valid_nonvacuous" if val < 1.0 - 1.0e-10 else "valid_vacuous"
    cap = _float_or_none(maximum)
    if cap is None:
        return "valid_numeric"
    return "valid_nontrivial" if val < cap - 1.0e-10 else "valid_trivial_range_bound"


def _write_bound_comparison_outputs(rows: list[dict[str, Any]], output_dir: Path) -> None:
    long_fields = [
        "task", "rho", "method", "subject_model", "quantity_family", "theorem_quantity",
        "status", "valid", "confidence_failure", "tau_cert", "gamma_ramp", "bound_raw",
        "bound_capped", "target_global_max", "is_nontrivial", "support_max_backend",
        "source_tail_bound", "radius", "residual", "failure_reason",
    ]
    long_rows: list[dict[str, Any]] = []
    for row in rows:
        task = row.get("model", row.get("task", ""))
        rho = row.get("rho", "")
        tau = row.get("tau_certificate", "")
        gamma = row.get("ramp_width", "")
        pafo_conf = _float_or_none(row.get("pafo_confidence"))
        gao_conf = _float_or_none(row.get("gao_confidence"))
        mro_conf = _float_or_none(row.get("mro_confidence"))
        long_rows.extend([
            {
                "task": task, "rho": rho, "method": "PAFO", "subject_model": "pafo_model",
                "quantity_family": "tail_probability", "theorem_quantity": "P(pafo_score>tau)",
                "status": _bound_status(row.get("pafo_bound"), probability=True),
                "valid": row.get("pafo_valid", ""), "confidence_failure": "" if pafo_conf is None else 1.0 - pafo_conf,
                "tau_cert": tau, "gamma_ramp": gamma, "bound_raw": row.get("pafo_bound", ""),
                "bound_capped": row.get("pafo_bound", ""), "target_global_max": 1.0,
                "is_nontrivial": _bound_status(row.get("pafo_bound"), probability=True) == "valid_nonvacuous",
                "support_max_backend": "probability_unit_interval", "source_tail_bound": row.get("pafo_bound", ""),
                "radius": "", "residual": "", "failure_reason": row.get("domain_failure_reason", ""),
            },
            {
                "task": task, "rho": rho, "method": "PAFO", "subject_model": "pafo_model",
                "quantity_family": "mean_task_loss", "theorem_quantity": "converted_from_p2l_tail",
                "status": row.get("pafo_mean_task_status", ""), "valid": bool(row.get("pafo_mean_task_bound", "") != ""),
                "confidence_failure": "" if pafo_conf is None else 1.0 - pafo_conf,
                "tau_cert": tau, "gamma_ramp": gamma, "bound_raw": row.get("pafo_mean_task_bound", ""),
                "bound_capped": row.get("pafo_mean_task_bound", ""), "target_global_max": row.get("pafo_mean_task_global_max", ""),
                "is_nontrivial": row.get("pafo_mean_task_status", "") == "valid_nontrivial",
                "support_max_backend": "exact_coordinate_box", "source_tail_bound": row.get("pafo_bound", ""),
                "radius": "", "residual": "", "failure_reason": "",
            },
            {
                "task": task, "rho": rho, "method": "PAFO", "subject_model": "pafo_model",
                "quantity_family": "mean_active_score", "theorem_quantity": "converted_from_p2l_tail",
                "status": row.get("pafo_mean_score_status", ""), "valid": bool(row.get("pafo_mean_score_bound", "") != ""),
                "confidence_failure": "" if pafo_conf is None else 1.0 - pafo_conf,
                "tau_cert": tau, "gamma_ramp": gamma, "bound_raw": row.get("pafo_mean_score_bound", ""),
                "bound_capped": row.get("pafo_mean_score_bound", ""), "target_global_max": row.get("pafo_mean_score_global_max", ""),
                "is_nontrivial": row.get("pafo_mean_score_status", "") == "valid_nontrivial",
                "support_max_backend": "exact_coordinate_box", "source_tail_bound": row.get("pafo_bound", ""),
                "radius": "", "residual": "", "failure_reason": "",
            },
            {
                "task": task, "rho": rho, "method": "Gao", "subject_model": "full_cvxpy_model",
                "quantity_family": "tail_probability", "theorem_quantity": "ramp_tail_surrogate",
                "status": row.get("gao_ramp_status", ""), "valid": row.get("gao_valid", ""),
                "confidence_failure": "" if gao_conf is None else 1.0 - gao_conf,
                "tau_cert": tau, "gamma_ramp": gamma, "bound_raw": row.get("gao_ramp_uncapped", ""),
                "bound_capped": row.get("gao_ramp_bound", ""), "target_global_max": 1.0,
                "is_nontrivial": _bound_status(row.get("gao_ramp_bound"), probability=True) == "valid_nonvacuous",
                "support_max_backend": "probability_unit_interval", "source_tail_bound": "",
                "radius": row.get("gao_radius", ""), "residual": row.get("gao_residual", ""),
                "failure_reason": row.get("gao_failure_reason", ""),
            },
            {
                "task": task, "rho": rho, "method": "Gao", "subject_model": "full_cvxpy_model",
                "quantity_family": "mean_task_loss", "theorem_quantity": "original_gao_mean_task_loss",
                "status": _bound_status(row.get("gao_mean_task_capped"), maximum=row.get("gao_mean_task_global_max")),
                "valid": row.get("gao_valid", ""), "confidence_failure": "" if gao_conf is None else 1.0 - gao_conf,
                "tau_cert": "", "gamma_ramp": "", "bound_raw": row.get("gao_mean_task_raw", ""),
                "bound_capped": row.get("gao_mean_task_capped", ""), "target_global_max": row.get("gao_mean_task_global_max", ""),
                "is_nontrivial": row.get("gao_mean_task_is_nontrivial", ""),
                "support_max_backend": "exact_coordinate_box", "source_tail_bound": "",
                "radius": row.get("gao_radius", ""), "residual": row.get("gao_residual", ""),
                "failure_reason": row.get("gao_failure_reason", ""),
            },
            {
                "task": task, "rho": rho, "method": "Gao", "subject_model": "full_cvxpy_model",
                "quantity_family": "mean_active_score", "theorem_quantity": "gao_mean_pafo_active_score",
                "status": row.get("gao_mean_score_status", ""), "valid": bool(row.get("gao_mean_score_capped", "") != ""),
                "confidence_failure": "" if gao_conf is None else 1.0 - gao_conf,
                "tau_cert": "", "gamma_ramp": "", "bound_raw": row.get("gao_mean_score_raw", ""),
                "bound_capped": row.get("gao_mean_score_capped", ""), "target_global_max": row.get("gao_mean_score_global_max", ""),
                "is_nontrivial": row.get("gao_mean_score_is_nontrivial", ""),
                "support_max_backend": "exact_coordinate_box", "source_tail_bound": "",
                "radius": row.get("gao_radius", ""), "residual": row.get("gao_residual", ""),
                "failure_reason": row.get("gao_failure_reason", ""),
            },
            {
                "task": task, "rho": rho, "method": "MRO", "subject_model": "mro_theorem_radius_model",
                "quantity_family": "tail_probability", "theorem_quantity": "ramp_tail_surrogate",
                "status": row.get("mro_ramp_status", ""), "valid": row.get("mro_valid", ""),
                "confidence_failure": "" if mro_conf is None else 1.0 - mro_conf,
                "tau_cert": tau, "gamma_ramp": gamma, "bound_raw": row.get("mro_ramp_uncapped", ""),
                "bound_capped": row.get("mro_ramp_bound", ""), "target_global_max": 1.0,
                "is_nontrivial": _bound_status(row.get("mro_ramp_bound"), probability=True) == "valid_nonvacuous",
                "support_max_backend": "probability_unit_interval", "source_tail_bound": "",
                "radius": row.get("mro_total_radius", ""), "residual": "", "failure_reason": row.get("mro_failure_reason", ""),
            },
            {
                "task": task, "rho": rho, "method": "MRO", "subject_model": "mro_theorem_radius_model",
                "quantity_family": "mean_task_loss", "theorem_quantity": "original_mro_mean_task_loss",
                "status": _bound_status(row.get("mro_mean_task_capped"), maximum=row.get("mro_mean_task_global_max")),
                "valid": row.get("mro_valid", ""), "confidence_failure": "" if mro_conf is None else 1.0 - mro_conf,
                "tau_cert": "", "gamma_ramp": "", "bound_raw": row.get("mro_mean_task_raw", ""),
                "bound_capped": row.get("mro_mean_task_capped", ""), "target_global_max": row.get("mro_mean_task_global_max", ""),
                "is_nontrivial": row.get("mro_mean_task_is_nontrivial", ""),
                "support_max_backend": "exact_coordinate_box", "source_tail_bound": "",
                "radius": row.get("mro_total_radius", ""), "residual": "", "failure_reason": row.get("mro_failure_reason", ""),
            },
            {
                "task": task, "rho": rho, "method": "MRO", "subject_model": "mro_theorem_radius_model",
                "quantity_family": "mean_active_score", "theorem_quantity": "original_mro_mean_active_score",
                "status": _bound_status(row.get("mro_mean_score_capped"), maximum=row.get("mro_mean_score_global_max")),
                "valid": row.get("mro_valid", ""), "confidence_failure": "" if mro_conf is None else 1.0 - mro_conf,
                "tau_cert": "", "gamma_ramp": "", "bound_raw": row.get("mro_mean_score_raw", ""),
                "bound_capped": row.get("mro_mean_score_capped", ""), "target_global_max": row.get("mro_mean_score_global_max", ""),
                "is_nontrivial": row.get("mro_mean_score_is_nontrivial", ""),
                "support_max_backend": "exact_coordinate_box", "source_tail_bound": "",
                "radius": row.get("mro_total_radius", ""), "residual": "", "failure_reason": row.get("mro_failure_reason", ""),
            },
        ])
    with (output_dir / "certificate_bounds_long.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=long_fields)
        writer.writeheader()
        writer.writerows(long_rows)
    wide_fields = [
        "task", "rho", "pafo_tail", "gao_tail", "gao_tail_uncapped", "mro_tail", "mro_tail_uncapped",
        "pafo_mean_task", "gao_mean_task_raw", "gao_mean_task_capped", "mro_mean_task_raw", "mro_mean_task_capped",
        "pafo_mean_score", "gao_mean_score_raw", "gao_mean_score_capped", "mro_mean_score_raw", "mro_mean_score_capped",
        "pafo_vs_gao_tail_gap", "pafo_vs_mro_tail_gap",
        "pafo_vs_gao_mean_task_gap", "pafo_vs_mro_mean_task_gap",
        "pafo_vs_gao_mean_score_gap", "pafo_vs_mro_mean_score_gap",
        "gao_tail_minus_pafo_tail", "mro_tail_minus_pafo_tail",
        "gao_mean_task_capped_minus_pafo", "mro_mean_task_capped_minus_pafo",
        "gao_mean_score_capped_minus_pafo", "mro_mean_score_capped_minus_pafo",
        "comparison_type",
    ]
    wide_rows = []
    for row in rows:
        gao_tail_gap = _gap(row.get("gao_ramp_bound", ""), row.get("pafo_bound", ""))
        mro_tail_gap = _gap(row.get("mro_ramp_bound", ""), row.get("pafo_bound", ""))
        gao_task_gap = _gap(row.get("gao_mean_task_capped", ""), row.get("pafo_mean_task_bound", ""))
        mro_task_gap = _gap(row.get("mro_mean_task_capped", ""), row.get("pafo_mean_task_bound", ""))
        gao_score_gap = _gap(row.get("gao_mean_score_capped", ""), row.get("pafo_mean_score_bound", ""))
        mro_score_gap = _gap(row.get("mro_mean_score_capped", ""), row.get("pafo_mean_score_bound", ""))
        wide_rows.append({
            "task": row.get("model", row.get("task", "")),
            "rho": row.get("rho", ""),
            "pafo_tail": row.get("pafo_bound", ""),
            "gao_tail": row.get("gao_ramp_bound", ""),
            "gao_tail_uncapped": row.get("gao_ramp_uncapped", ""),
            "mro_tail": row.get("mro_ramp_bound", ""),
            "mro_tail_uncapped": row.get("mro_ramp_uncapped", ""),
            "pafo_mean_task": row.get("pafo_mean_task_bound", ""),
            "gao_mean_task_raw": row.get("gao_mean_task_raw", ""),
            "gao_mean_task_capped": row.get("gao_mean_task_capped", ""),
            "mro_mean_task_raw": row.get("mro_mean_task_raw", ""),
            "mro_mean_task_capped": row.get("mro_mean_task_capped", ""),
            "pafo_mean_score": row.get("pafo_mean_score_bound", ""),
            "gao_mean_score_raw": row.get("gao_mean_score_raw", ""),
            "gao_mean_score_capped": row.get("gao_mean_score_capped", ""),
            "mro_mean_score_raw": row.get("mro_mean_score_raw", ""),
            "mro_mean_score_capped": row.get("mro_mean_score_capped", ""),
            "pafo_vs_gao_tail_gap": gao_tail_gap,
            "pafo_vs_mro_tail_gap": mro_tail_gap,
            "pafo_vs_gao_mean_task_gap": gao_task_gap,
            "pafo_vs_mro_mean_task_gap": mro_task_gap,
            "pafo_vs_gao_mean_score_gap": gao_score_gap,
            "pafo_vs_mro_mean_score_gap": mro_score_gap,
            "gao_tail_minus_pafo_tail": gao_tail_gap,
            "mro_tail_minus_pafo_tail": mro_tail_gap,
            "gao_mean_task_capped_minus_pafo": gao_task_gap,
            "mro_mean_task_capped_minus_pafo": mro_task_gap,
            "gao_mean_score_capped_minus_pafo": gao_score_gap,
            "mro_mean_score_capped_minus_pafo": mro_score_gap,
            "comparison_type": "end_to_end_different_models",
        })
    with (output_dir / "certificate_bound_comparison_by_task_rho.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=wide_fields)
        writer.writeheader()
        writer.writerows(wide_rows)
    lines = [
        "# Certificate bound comparison",
        "",
        "Lower is better within each panel. Each row is a marginal certificate, not a simultaneous statement over all rho values.",
        "",
        "## Panel A: Tail probability",
        "",
        "Target: P(pafo_score(theta,Z)>tau). Values are capped probability bounds in [0,1]; uncapped Gao/MRO diagnostics are in the CSV.",
        "",
        "| rho | PAFO/P2L on PAFO model | Gao ramp on Full-CVXPy model | MRO ramp on MRO model |",
        "|---:|---:|---:|---:|",
    ]
    for row in wide_rows:
        lines.append(
            f"| {float(row['rho']):.3g} | {_fmt_cell(row['pafo_tail'])} | {_fmt_cell(row['gao_tail'])} | {_fmt_cell(row['mro_tail'])} |"
        )
    lines.extend([
        "",
        "## Panel B: Original task-loss mean",
        "",
        "Target: E[task loss]. PAFO is the deterministic conversion from its P2L tail event; Gao/MRO columns are original mean-loss bounds support-capped over the declared transformed support.",
        "",
        "| rho | PAFO converted mean on PAFO model | Gao task mean on Full-CVXPy model | MRO task mean on MRO model |",
        "|---:|---:|---:|---:|",
    ])
    for row in wide_rows:
        lines.append(
            f"| {float(row['rho']):.3g} | {_fmt_cell(row['pafo_mean_task'])} | {_fmt_cell(row['gao_mean_task_capped'])} | {_fmt_cell(row['mro_mean_task_capped'])} |"
        )
    lines.extend([
        "",
        "## Panel C: PAFO active-score mean",
        "",
        "Target: E[pafo active score]. For regression this equals the task-loss panel; for classification it uses Gao's active-score family without the ramp factor.",
        "",
        "| rho | PAFO converted score mean | Gao score mean on Full-CVXPy model | MRO score mean on MRO model |",
        "|---:|---:|---:|---:|",
    ])
    for row in wide_rows:
        lines.append(
            f"| {float(row['rho']):.3g} | {_fmt_cell(row['pafo_mean_score'])} | {_fmt_cell(row['gao_mean_score_capped'])} | {_fmt_cell(row['mro_mean_score_capped'])} |"
        )
    (output_dir / "certificate_bound_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt_cell(value: Any) -> str:
    val = _float_or_none(value)
    if val is None:
        return ""
    return f"{val:.4g}"


def _classification_deviations(model_key: str) -> list[str]:
    cap = capability_for_model(model_key)
    return [
        "clean-certificate empirical DUALCORE/MRO CVX solves enforce configured compact caps; PAFO is audited against the same domain and fails closed if outside it",
        f"MRO population certificate is fail-closed for {model_key}: {cap.mro_theorem}",
        f"Gao classification certificate uses finite label-mismatch metric specialization: {cap.gao_theorem}",
        "DUALCORE theorem construction is fail-closed unless proof constants/H_lower are instantiated",
    ]


def _run_certificate_classification_experiment(cfg: dict[str, Any], rho_override: list[float] | None) -> list[dict[str, Any]]:
    cert_cfg = dict(cfg.get("certificate_track", {}) or {})
    cert_cfg.setdefault("output_dir", f"results/certified_benchmark_bounds/{cfg['experiment']['name']}")
    cfg = dict(cfg)
    cfg["certificate_track"] = cert_cfg
    clean_cfg = json.loads(json.dumps(cfg))
    clean_cfg["_track"] = "clean_certificate"
    clean_cfg.setdefault("dataset", {})
    clean_cfg["dataset"]["attack"] = {"mode": "clean"}
    if cert_cfg.get("hyperparameters"):
        clean_cfg["hyperparameters"] = _deep_update(clean_cfg.get("hyperparameters", {}) or {}, cert_cfg["hyperparameters"])
    manifests = calibrate_domains_for_config(clean_cfg, rho_override)
    _write_cap_calibration_report(manifests, Path("."))
    data = load_clean_certificate_classification_data(clean_cfg)
    model_key = clean_cfg["model"]["name"]
    model = get_model(model_key)
    module = load_kernel(model_key)
    confidence = ConfidencePlan(
        total_delta=float(cert_cfg.get("delta", 0.05)),
        mode=str(cert_cfg.get("confidence_mode", "marginal")),
        num_claims=int(cert_cfg.get("num_claims", 1)),
    )
    delta_eff = confidence.effective_delta()
    gamma = float(cert_cfg.get("ramp_width", 0.1))
    output_dir = Path(cert_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []
    deviations = _classification_deviations(model_key)
    for rho in rho_values_from_config(clean_cfg, rho_override):
        start = time.perf_counter()
        manifest = manifests[float(rho)]
        run_cfg = _with_domain_manifest(_apply_rho_overrides(clean_cfg, rho), manifest)
        parameter_radius = float(manifest.w_radius or run_cfg.get("certificate_track", {}).get("parameter_radius", 10.0))
        lambda_cap = manifest.lambda_cap
        hp = _hp_for_rho(run_cfg, rho)
        kappa = float(run_cfg["model"].get("kappa", 0.5))
        tau_nominal = _derive_tau(hp, hp.get("tau", 1e-2), task=model_key)
        tau_certificate = float(tau_nominal)
        pafo_failure = ""
        dual_failure = ""
        mro_failure = ""
        pafo_row_raw: dict[str, Any] = {}
        dual_row_raw: dict[str, Any] = {}
        mro_row_raw: dict[str, Any] = {}
        try:
            pafo_row_raw = model.run_method("pafo", data.bundle, float(rho), run_cfg)
            w_pafo, lam_pafo = _extract_classifier_row(pafo_row_raw, model_key)
        except Exception as exc:
            pafo_failure = f"{type(exc).__name__}: {exc}"
            w_pafo = np.zeros(data.bundle.d, dtype=np.float64)
            lam_pafo = 0.0
        try:
            dual_row_raw = model.run_method("dualcore_cvxpy", data.bundle, float(rho), run_cfg)
        except Exception as exc:
            dual_failure = f"{type(exc).__name__}: {exc}"
        try:
            mro_row_raw = model.run_method("MRO-CVX-same-rho", data.bundle, float(rho), run_cfg)
        except Exception as exc:
            mro_failure = f"{type(exc).__name__}: {exc}"
        if pafo_failure:
            pafo_cert = invalid_certificate(
                name="pafo_p2l_tail",
                event="P(pafo_score(theta,Z) > tau_certificate)",
                theorem_reference="P2L selected-prefix tail certificate",
                failure_reason=f"PAFO certificate training failed: {pafo_failure}",
            )
            test_acc = ""
            test_tail = ""
            test_ramp = ""
            pafo_time = ""
            selected_size = ""
            warnings = pafo_cert.failure_reason or ""
        else:
            cert_scores = _classification_score(module, model_key, data.bundle.X_train, data.bundle.y_train, w_pafo, lam_pafo, kappa, hp)
            test_scores = _classification_score(module, model_key, data.bundle.X_test, data.bundle.y_test, w_pafo, lam_pafo, kappa, hp)
            pafo_cert = _pafo_certificate_result(
                data.bundle.n_train,
                int(pafo_row_raw.get("T_size", data.bundle.n_train)),
                delta_eff,
                bool(pafo_row_raw.get("p2l_stop_satisfied", False)) and bool(pafo_row_raw.get("certified_run", False)),
                type("StatsView", (), {
                    "termination_reason": pafo_row_raw.get("termination_reason", ""),
                })(),
            )
            test_acc = _classification_metric(module, model_key, data, w_pafo)
            test_tail = float(np.mean(test_scores > tau_certificate))
            test_ramp = float(np.mean(ramp_values(test_scores, tau_certificate, gamma)))
            pafo_time = float(pafo_row_raw.get("time_total", 0.0))
            selected_size = int(pafo_row_raw.get("T_size", data.bundle.n_train))
            warnings = ""
        if dual_failure:
            warnings = "; ".join(filter(None, [warnings, f"Empirical dualcore failed: {dual_failure}"]))
        if mro_failure:
            warnings = "; ".join(filter(None, [warnings, f"Empirical MRO failed: {mro_failure}"]))
        lambda_cap_value = None if lambda_cap in ("", None) else float(lambda_cap)
        theta_for_domain = None if pafo_failure else w_pafo
        domain = parameter_domain_manifest(
            parameter_dimension=data.bundle.d,
            parameter_radius=parameter_radius,
            lambda_cap=lambda_cap_value,
            theta=theta_for_domain,
            chosen_from="pilot",
        )
        domain_feasible, domain_failure_reason, cert_boundary_ratio, boundary_warning, boundary_hit = _classification_domain_check(w_pafo, lam_pafo, manifest)
        if not pafo_failure and not domain_feasible:
            pafo_cert = invalid_certificate(
                name="pafo_p2l_tail",
                event="P(pafo_score(theta,Z) > tau_certificate)",
                theorem_reference="P2L selected-prefix tail certificate",
                failure_reason=domain_failure_reason,
            )
            warnings = "; ".join(filter(None, [warnings, pafo_cert.failure_reason or ""]))
        dual_cert = unavailable_dualcore_certificate(
            task=model_key,
            event="uniform objective approximation over compact classification domain",
            reason="DUALCORE proof-constant instantiation and certified positive H_lower are not yet available for this task/run",
        )
        mro_cert = invalid_certificate(
            name="mro_population_bound",
            event="E_P[loss(theta,Z)] and PAFO ramp event",
            theorem_reference="Wang et al. MRO Theorem 3.3",
            failure_reason="Original MRO theorem is unsupported for ordinary discrete-label SVM/logistic clustering because centroids can leave the label support.",
        )
        full_model = _certified_classification_full_model(
            model, model_key, data, run_cfg, rho, parameter_radius, lambda_cap
        )
        if not full_model.valid or full_model.parameters is None:
            gao_mean = _invalid_theorem_bound(
                method="Gao",
                task=model_key,
                theorem_quantity="original_expected_classification_loss",
                subject_model="full_cvxpy_model",
                status="solver_invalid",
                event="E_P[loss(theta,Z)]",
                reason=full_model.failure_reason or "Full-CVXPy classification model is invalid.",
                confidence_failure=delta_eff,
            )
            gao_ramp = _invalid_theorem_bound(
                method="Gao",
                task=model_key,
                theorem_quantity="pafo_aligned_ramp_tail_probability",
                subject_model="full_cvxpy_model",
                status="solver_invalid",
                event="P(pafo_score(theta,Z) > tau_certificate)",
                reason=full_model.failure_reason or "Full-CVXPy classification model is invalid.",
                confidence_failure=delta_eff,
            )
            gao_score_mean = _invalid_theorem_bound(
                method="Gao",
                task=model_key,
                theorem_quantity="expected_pafo_active_score",
                subject_model="full_cvxpy_model",
                status="solver_invalid",
                event="E_P[pafo_score(theta,Z)]",
                reason=full_model.failure_reason or "Full-CVXPy classification model is invalid.",
                confidence_failure=delta_eff,
            )
            full_task_max = classification_global_maximum(
                model_key=model_key,
                w=np.zeros(data.bundle.d, dtype=np.float64),
                lam=0.0,
                support=_classification_support_with_label_cost(data, kappa),
                kappa_label=kappa,
                target_quantity="original_task_loss",
            )
            full_score_max = classification_global_maximum(
                model_key=model_key,
                w=np.zeros(data.bundle.d, dtype=np.float64),
                lam=0.0,
                support=_classification_support_with_label_cost(data, kappa),
                kappa_label=kappa,
                target_quantity="pafo_active_score",
            )
        else:
            w_full = np.asarray(full_model.parameters["w"], dtype=np.float64)
            lam_full = float(full_model.parameters["lambda"])
            class_support = _classification_support_with_label_cost(data, kappa)
            loss_values = _classification_loss_values(model_key, data.bundle.X_train, data.bundle.y_train, w_full)
            score_values = _classification_score(
                module, model_key, data.bundle.X_train, data.bundle.y_train, w_full, lam_full, kappa, hp
            )
            loss_lip = classification_loss_lipschitz_bound(parameter_radius, data.support.feature_radius, kappa)
            gao_mean = gao_theorem_bound(
                method="Gao",
                task=model_key,
                theorem_quantity="original_expected_classification_loss",
                subject_model="full_cvxpy_model",
                empirical_mean=float(np.mean(loss_values)),
                n=data.bundle.n_train,
                delta_eff=delta_eff,
                support=class_support,
                parameter_dimension=data.bundle.d,
                parameter_radius=parameter_radius,
                lipschitz_z=loss_lip,
                chi_param_bar=data.support.feature_radius,
                event="E_P[loss(theta,Z)]",
                probability=False,
            )
            score_chi = classification_score_parameter_envelope(data.support.feature_radius, kappa)
            joint_cover_radius = float(manifest.derived_joint_covering_radius or parameter_radius)
            gao_score_mean = gao_theorem_bound(
                method="Gao",
                task=model_key,
                theorem_quantity="expected_pafo_active_score",
                subject_model="full_cvxpy_model",
                empirical_mean=float(np.mean(score_values)),
                n=data.bundle.n_train,
                delta_eff=delta_eff,
                support=class_support,
                parameter_dimension=data.bundle.d + 1,
                parameter_radius=joint_cover_radius,
                lipschitz_z=loss_lip,
                chi_param_bar=score_chi,
                event="E_P[pafo_score(theta,Z)]",
                probability=False,
            )
            gao_ramp = gao_theorem_bound(
                method="Gao",
                task=model_key,
                theorem_quantity="pafo_aligned_ramp_tail_probability",
                subject_model="full_cvxpy_model",
                empirical_mean=float(np.mean(ramp_values(score_values, tau_certificate, gamma))),
                n=data.bundle.n_train,
                delta_eff=delta_eff,
                support=class_support,
                parameter_dimension=data.bundle.d + 1,
                parameter_radius=joint_cover_radius,
                lipschitz_z=loss_lip * ramp_lipschitz(gamma),
                chi_param_bar=score_chi * ramp_lipschitz(gamma),
                event="P(pafo_score(theta,Z) > tau_certificate)",
                probability=True,
            )
            full_task_max = classification_global_maximum(
                model_key=model_key,
                w=w_full,
                lam=lam_full,
                support=class_support,
                kappa_label=kappa,
                target_quantity="original_task_loss",
            )
            full_score_max = classification_global_maximum(
                model_key=model_key,
                w=w_full,
                lam=lam_full,
                support=class_support,
                kappa_label=kappa,
                target_quantity="pafo_active_score",
            )
        class_support = _classification_support_with_label_cost(data, kappa)
        pafo_task_max = classification_global_maximum(
            model_key=model_key,
            w=w_pafo,
            lam=lam_pafo,
            support=class_support,
            kappa_label=kappa,
            target_quantity="original_task_loss",
        )
        pafo_score_max = classification_global_maximum(
            model_key=model_key,
            w=w_pafo,
            lam=lam_pafo,
            support=class_support,
            kappa_label=kappa,
            target_quantity="pafo_active_score",
        )
        pafo_mean_task = convert_p2l_tail_to_mean(
            tail_result=pafo_cert,
            target_maximum=pafo_task_max,
            tau_cert=tau_certificate,
            task=model_key,
            rho=float(rho),
            subject_model="pafo_model",
            target_quantity="original_task_loss",
        )
        pafo_mean_score = convert_p2l_tail_to_mean(
            tail_result=pafo_cert,
            target_maximum=pafo_score_max,
            tau_cert=tau_certificate,
            task=model_key,
            rho=float(rho),
            subject_model="pafo_model",
            target_quantity="pafo_active_score",
        )
        gao_mean_task_fields = _support_capped_row_fields("gao_mean_task", gao_mean.value, full_task_max)
        gao_mean_score_fields = _support_capped_row_fields("gao_mean_score", gao_score_mean.value, full_score_max)
        dual_acc = dual_row_raw.get("test_acc", "")
        mro_acc = mro_row_raw.get("test_acc", "")
        dual_time = dual_row_raw.get("time_total", "")
        mro_time = mro_row_raw.get("time_total", "")
        dual_theta_norm = dual_row_raw.get("w_norm", "")
        mro_theta_norm = mro_row_raw.get("w_norm", "")
        drlr_result = None
        drlr_gao_mean = _invalid_theorem_bound(
            method="Gao",
            task=model_key,
            theorem_quantity="original_expected_classification_loss",
            subject_model="drlr_lpadmm_model",
            status="not_applicable_model_specific" if model_key != "logistic" else "solver_invalid",
            event="E_P[loss(theta,Z)]",
            reason="DRLR-LPADMM is model-specific to logistic." if model_key != "logistic" else "DRLR-LPADMM theorem run did not complete.",
            confidence_failure=delta_eff,
        )
        drlr_gao_ramp = _invalid_theorem_bound(
            method="Gao",
            task=model_key,
            theorem_quantity="pafo_aligned_ramp_tail_probability",
            subject_model="drlr_lpadmm_model",
            status="not_applicable_model_specific" if model_key != "logistic" else "solver_invalid",
            event="P(pafo_score(theta,Z) > tau_certificate)",
            reason="DRLR-LPADMM is model-specific to logistic." if model_key != "logistic" else "DRLR-LPADMM theorem run did not complete.",
            confidence_failure=delta_eff,
        )
        drlr_warning = ""
        if model_key == "logistic":
            try:
                lambda_track = float(manifest.lambda_cap or parameter_radius)
                drlr_cfg = DRLRTheoremConfig.from_dict((hp.get("drlr_lpadmm", {}) or {}))
                drlr_result = solve_drlr_certified(
                    data.bundle.X_train,
                    data.bundle.y_train,
                    rho_w=float(rho),
                    kappa_label=float(kappa),
                    config=drlr_cfg,
                    X_test=data.bundle.X_test,
                    y_test=data.bundle.y_test,
                    lambda_track=lambda_track,
                )
                class_support = _classification_support_with_label_cost(data, kappa)
                w_drlr = np.asarray(drlr_result.beta, dtype=np.float64)
                lam_drlr = float(drlr_result.lambda_opt)
                drlr_domain_ok, drlr_domain_reason, _drlr_ratio, _drlr_warn, _drlr_hit = _classification_domain_check(w_drlr, lam_drlr, manifest)
                if not drlr_domain_ok:
                    raise ValueError(
                        f"DRLR-LPADMM returned parameter outside frozen theorem domain: {drlr_domain_reason}"
                    )
                loss_lip = classification_loss_lipschitz_bound(parameter_radius, data.support.feature_radius, kappa)
                drlr_loss_values = _classification_loss_values(model_key, data.bundle.X_train, data.bundle.y_train, w_drlr)
                drlr_score_values = _classification_score(
                    module, model_key, data.bundle.X_train, data.bundle.y_train, w_drlr, lam_drlr, kappa, hp
                )
                drlr_gao_mean = gao_theorem_bound(
                    method="Gao",
                    task=model_key,
                    theorem_quantity="original_expected_classification_loss",
                    subject_model="drlr_lpadmm_model",
                    empirical_mean=float(np.mean(drlr_loss_values)),
                    n=data.bundle.n_train,
                    delta_eff=delta_eff,
                    support=class_support,
                    parameter_dimension=data.bundle.d,
                    parameter_radius=float(manifest.derived_joint_covering_radius or parameter_radius),
                    lipschitz_z=loss_lip,
                    chi_param_bar=data.support.feature_radius,
                    event="E_P[loss(theta,Z)]",
                    probability=False,
                )
                drlr_score_chi = classification_score_parameter_envelope(data.support.feature_radius, kappa)
                drlr_gao_ramp = gao_theorem_bound(
                    method="Gao",
                    task=model_key,
                    theorem_quantity="pafo_aligned_ramp_tail_probability",
                    subject_model="drlr_lpadmm_model",
                    empirical_mean=float(np.mean(ramp_values(drlr_score_values, tau_certificate, gamma))),
                    n=data.bundle.n_train,
                    delta_eff=delta_eff,
                    support=class_support,
                    parameter_dimension=data.bundle.d + 1,
                    parameter_radius=parameter_radius,
                    lipschitz_z=loss_lip * ramp_lipschitz(gamma),
                    chi_param_bar=drlr_score_chi * ramp_lipschitz(gamma),
                    event="P(pafo_score(theta,Z) > tau_certificate)",
                    probability=True,
                )
            except Exception as exc:
                drlr_warning = f"DRLR theorem track failed: {type(exc).__name__}: {exc}"
        epi_result = None
        epi_gao_mean = _invalid_theorem_bound(
            method="Gao",
            task=model_key,
            theorem_quantity="original_expected_classification_loss",
            subject_model="epi_drsvm_model",
            status="not_applicable_model_specific" if model_key != "svm" else "solver_invalid",
            event="E_P[loss(theta,Z)]",
            reason="EPI-DRSVM is model-specific to SVM." if model_key != "svm" else "EPI-DRSVM theorem run did not complete.",
            confidence_failure=delta_eff,
        )
        epi_gao_ramp = _invalid_theorem_bound(
            method="Gao",
            task=model_key,
            theorem_quantity="pafo_aligned_ramp_tail_probability",
            subject_model="epi_drsvm_model",
            status="not_applicable_model_specific" if model_key != "svm" else "solver_invalid",
            event="P(pafo_score(theta,Z) > tau_certificate)",
            reason="EPI-DRSVM is model-specific to SVM." if model_key != "svm" else "EPI-DRSVM theorem run did not complete.",
            confidence_failure=delta_eff,
        )
        epi_warning = ""
        if model_key == "svm":
            try:
                epi_cfg = EpiDRSVMTheoremConfig.from_dict((hp.get("epi_drsvm", {}) or {}))
                epi_result = solve_epi_isg(
                    data.bundle.X_train,
                    data.bundle.y_train,
                    rho_w=float(rho),
                    kappa_label=float(kappa),
                    config=epi_cfg,
                    theorem_mode=True,
                    X_test=data.bundle.X_test,
                    y_test=data.bundle.y_test,
                    w_radius=manifest.w_radius,
                    lambda_cap=manifest.lambda_cap,
                )
                class_support = _classification_support_with_label_cost(data, kappa)
                w_epi = np.asarray(epi_result.w, dtype=np.float64)
                lam_epi = float(epi_result.lam)
                epi_domain_ok, epi_domain_reason, _epi_ratio, _epi_warn, _epi_hit = _classification_domain_check(w_epi, lam_epi, manifest)
                if not epi_domain_ok:
                    raise ValueError(
                        f"EPI-DRSVM returned parameter outside frozen theorem domain: {epi_domain_reason}"
                    )
                loss_lip = classification_loss_lipschitz_bound(parameter_radius, data.support.feature_radius, kappa)
                epi_loss_values = _classification_loss_values(model_key, data.bundle.X_train, data.bundle.y_train, w_epi)
                epi_score_values = _classification_score(
                    module, model_key, data.bundle.X_train, data.bundle.y_train, w_epi, lam_epi, kappa, hp
                )
                epi_gao_mean = gao_theorem_bound(
                    method="Gao",
                    task=model_key,
                    theorem_quantity="original_expected_classification_loss",
                    subject_model="epi_drsvm_model",
                    empirical_mean=float(np.mean(epi_loss_values)),
                    n=data.bundle.n_train,
                    delta_eff=delta_eff,
                    support=class_support,
                    parameter_dimension=data.bundle.d,
                    parameter_radius=float(manifest.derived_joint_covering_radius or parameter_radius),
                    lipschitz_z=loss_lip,
                    chi_param_bar=data.support.feature_radius,
                    event="E_P[loss(theta,Z)]",
                    probability=False,
                )
                epi_score_chi = classification_score_parameter_envelope(data.support.feature_radius, kappa)
                epi_gao_ramp = gao_theorem_bound(
                    method="Gao",
                    task=model_key,
                    theorem_quantity="pafo_aligned_ramp_tail_probability",
                    subject_model="epi_drsvm_model",
                    empirical_mean=float(np.mean(ramp_values(epi_score_values, tau_certificate, gamma))),
                    n=data.bundle.n_train,
                    delta_eff=delta_eff,
                    support=class_support,
                    parameter_dimension=data.bundle.d + 1,
                    parameter_radius=parameter_radius,
                    lipschitz_z=loss_lip * ramp_lipschitz(gamma),
                    chi_param_bar=epi_score_chi * ramp_lipschitz(gamma),
                    event="P(pafo_score(theta,Z) > tau_certificate)",
                    probability=True,
                )
            except Exception as exc:
                epi_warning = f"EPI theorem track failed: {type(exc).__name__}: {exc}"
        row = {
            "track": "clean_certificate",
            "task": data.bundle.task,
            "dataset": data.bundle.name,
            "model": model_key,
            "seed": int(run_cfg["experiment"].get("seed", 0)),
            "rho": float(rho),
            "n_pilot": int(data.pilot_indices.size),
            "n_cert": int(data.bundle.n_train),
            "n_test": int(data.bundle.n_test),
            **_domain_row_fields(manifest, cert_boundary_ratio, boundary_warning, boundary_hit, domain_feasible, domain_failure_reason),
            "support_diameter": float(_classification_support_with_label_cost(data, kappa).diameter),
            "parameter_radius": parameter_radius,
            "lambda_cap": lambda_cap,
            "parameter_dimension": domain.parameter_dimension,
            "theta_norm": domain.theta_norm if domain.theta_norm is not None else "",
            "parameter_boundary_hit": boundary_hit,
            "dualcore_theta_norm": dual_theta_norm,
            "dualcore_parameter_boundary_hit": _norm_boundary_hit(dual_theta_norm, parameter_radius),
            "mro_theta_norm": mro_theta_norm,
            "mro_parameter_boundary_hit": _norm_boundary_hit(mro_theta_norm, parameter_radius),
            "tau_nominal": tau_nominal,
            "tau_certificate": tau_certificate,
            "ramp_width": gamma,
            "model_subject": "pafo_model",
            "pafo_valid": pafo_cert.valid,
            "pafo_selected_size": selected_size,
            "pafo_bound": pafo_cert.value if pafo_cert.value is not None else "",
            **_mean_conversion_row_fields(pafo_mean_task, pafo_mean_score),
            "pafo_confidence": pafo_cert.confidence if pafo_cert.confidence is not None else "",
            "pafo_oracle_residual": pafo_row_raw.get("avg_stationarity_residual", ""),
            "pafo_bundle_gap": pafo_row_raw.get("bundle_last_master_gap", ""),
            "canonical_dualcore_size": dual_row_raw.get("C_size", ""),
            "canonical_dualcore_empirical_full_objective": dual_row_raw.get("objective", ""),
            "canonical_dualcore_time": dual_time,
            "certified_dualcore_valid": dual_cert.valid,
            "certified_dualcore_epsilon": "",
            "certified_dualcore_confidence": "",
            "certified_dualcore_required_size": "",
            "certified_dualcore_factor": "",
            "certified_dualcore_failure_reason": dual_cert.failure_reason,
            "mro_valid": mro_cert.valid,
            "mro_K": mro_row_raw.get("mro_k", ""),
            "mro_eta": mro_row_raw.get("mro_eta_p", ""),
            "mro_cluster_radius": mro_row_raw.get("mro_eta_root", ""),
            "mro_base_radius": "",
            "mro_total_radius": "",
            "mro_mean_bound": "",
            "mro_ramp_bound": "",
            "mro_ramp_method": "unsupported_classification_centroids",
            "mro_confidence": "",
            "mro_failure_reason": mro_cert.failure_reason,
            "mro_mean_status": "outside_theorem_scope",
            "mro_ramp_status": "outside_theorem_scope",
            "mro_ramp_uncapped": "",
            "mro_mean_task_raw": "",
            "mro_mean_task_capped": "",
            "mro_mean_task_global_max": "",
            "mro_mean_task_is_nontrivial": "",
            "mro_mean_score_raw": "",
            "mro_mean_score_capped": "",
            "mro_mean_score_global_max": "",
            "mro_mean_score_is_nontrivial": "",
            "mro_time": mro_time,
            "gao_valid": bool(gao_mean.valid and gao_ramp.valid),
            "gao_t1_constant": gao_mean.constants.get("tau_t1", ""),
            "gao_log_cover": gao_mean.constants.get("log_covering_number", ""),
            "gao_t": gao_mean.constants.get("confidence_t", ""),
            "gao_radius": gao_mean.radius if gao_mean.radius is not None else "",
            "gao_residual": gao_mean.residual if gao_mean.residual is not None else "",
            "gao_mean_bound": gao_mean.value if gao_mean.value is not None else "",
            "gao_ramp_bound": gao_ramp.value if gao_ramp.value is not None else "",
            "gao_confidence": "" if gao_mean.confidence_failure is None else 1.0 - float(gao_mean.confidence_failure),
            "gao_failure_reason": gao_mean.failure_reason or gao_ramp.failure_reason or "",
            "gao_mean_status": gao_mean.status,
            "gao_ramp_status": gao_ramp.status,
            "gao_ramp_uncapped": gao_ramp.uncapped_value if gao_ramp.uncapped_value is not None else "",
            "gao_subject": "full_cvxpy_model",
            **gao_mean_task_fields,
            **gao_mean_score_fields,
            "gao_mean_score_bound": gao_score_mean.value if gao_score_mean.value is not None else "",
            "drlr_valid": bool(drlr_result.valid) if drlr_result is not None else False,
            "drlr_status": drlr_result.status if drlr_result is not None else ("not_applicable_model_specific" if model_key != "logistic" else "solver_invalid"),
            "drlr_lambda": drlr_result.lambda_opt if drlr_result is not None else "",
            "drlr_objective_upper": drlr_result.robust_objective_upper if drlr_result is not None else "",
            "drlr_objective_lower": drlr_result.robust_objective_lower if drlr_result is not None else "",
            "drlr_certified_full_gap": drlr_result.certified_full_gap if drlr_result is not None else "",
            "drlr_outer_evaluations": drlr_result.outer_evaluations if drlr_result is not None else "",
            "drlr_inner_iterations": drlr_result.inner_iterations if drlr_result is not None else "",
            "drlr_beta_solves": drlr_result.beta_solves if drlr_result is not None else "",
            "drlr_primal_residual": drlr_result.final_primal_residual if drlr_result is not None else "",
            "drlr_dual_residual": drlr_result.final_dual_residual if drlr_result is not None else "",
            "drlr_beta_kkt_residual": drlr_result.final_beta_kkt_residual if drlr_result is not None else "",
            "drlr_paper_native_inner_theorem_valid": bool(drlr_result.paper_native_inner_theorem_valid) if drlr_result is not None else False,
            "drlr_full_empirical_gap_certificate_valid": bool(drlr_result.full_empirical_gap_certificate_valid) if drlr_result is not None else False,
            "drlr_test_accuracy": drlr_result.accuracy if drlr_result is not None and drlr_result.accuracy is not None else "",
            "drlr_time": drlr_result.total_runtime_s if drlr_result is not None else "",
            "drlr_gao_mean_bound": drlr_gao_mean.value if drlr_gao_mean.value is not None else "",
            "drlr_gao_ramp_bound": drlr_gao_ramp.value if drlr_gao_ramp.value is not None else "",
            "drlr_gao_mean_status": drlr_gao_mean.status,
            "drlr_gao_ramp_status": drlr_gao_ramp.status,
            "drlr_gao_ramp_uncapped": drlr_gao_ramp.uncapped_value if drlr_gao_ramp.uncapped_value is not None else "",
            "epi_valid": bool(epi_result.valid) if epi_result is not None else False,
            "epi_status": epi_result.status if epi_result is not None else ("not_applicable_model_specific" if model_key != "svm" else "solver_invalid"),
            "epi_lambda": epi_result.lam if epi_result is not None else "",
            "epi_objective_upper": epi_result.robust_objective_upper if epi_result is not None else "",
            "epi_objective_lower": epi_result.dual_lower_bound_cheap if epi_result is not None else "",
            "epi_empirical_gap_bound": epi_result.empirical_gap_bound if epi_result is not None else "",
            "epi_generic_rate_bound": epi_result.generic_rate_bound if epi_result is not None else "",
            "epi_paper_generic_rate_valid": bool(epi_result.paper_generic_rate_valid) if epi_result is not None else False,
            "epi_paper_linear_rate_valid": bool(epi_result.paper_linear_rate_valid) if epi_result is not None else False,
            "epi_a_posteriori_empirical_gap_valid": bool(epi_result.a_posteriori_empirical_gap_valid) if epi_result is not None else False,
            "epi_test_accuracy": epi_result.accuracy if epi_result is not None and epi_result.accuracy is not None else "",
            "epi_time": epi_result.total_runtime_s if epi_result is not None else "",
            "epi_gao_mean_bound": epi_gao_mean.value if epi_gao_mean.value is not None else "",
            "epi_gao_ramp_bound": epi_gao_ramp.value if epi_gao_ramp.value is not None else "",
            "epi_gao_mean_status": epi_gao_mean.status,
            "epi_gao_ramp_status": epi_gao_ramp.status,
            "epi_gao_ramp_uncapped": epi_gao_ramp.uncapped_value if epi_gao_ramp.uncapped_value is not None else "",
            "test_mean_loss": "",
            "test_tail_frequency": test_tail,
            "test_ramp_mean": test_ramp,
            "test_rmse": "",
            "test_accuracy": test_acc,
            "pafo_time": pafo_time,
            "dualcore_test_accuracy": dual_acc,
            "mro_test_accuracy": mro_acc,
            "dualcore_test_rmse": "",
            "mro_test_rmse": "",
            "pafo_beats_dualcore_rmse": False,
            "pafo_beats_dualcore_runtime": bool(pafo_time != "" and dual_time != "" and float(pafo_time) < float(dual_time)),
            "pafo_beats_mro_rmse": False,
            "pafo_beats_mro_runtime": bool(pafo_time != "" and mro_time != "" and float(pafo_time) < float(mro_time)),
            "pafo_beats_dualcore_accuracy": bool(test_acc != "" and dual_acc != "" and float(test_acc) >= float(dual_acc)),
            "pafo_beats_mro_accuracy": bool(test_acc != "" and mro_acc != "" and float(test_acc) >= float(mro_acc)),
            "certificate_compute_time": time.perf_counter() - start,
            "warnings": "; ".join(filter(None, [warnings, drlr_warning, epi_warning, *pafo_mean_task.warnings, *pafo_mean_score.warnings, *gao_mean.warnings, *gao_score_mean.warnings, *gao_ramp.warnings, *drlr_gao_mean.warnings, *drlr_gao_ramp.warnings, *epi_gao_mean.warnings, *epi_gao_ramp.warnings])),
            "deviations": "; ".join(deviations),
        }
        class_support = _classification_support_with_label_cost(data, kappa)
        task_definition = build_certificate_task_definition(
            data=data,
            model_key=model_key,
            loss_name="hinge" if model_key == "svm" else "softplus_logistic",
            loss_parameters={"kappa_label": float(kappa)},
            score_name="pafo_robust_classification_score",
            ground_metric="l2_plus_discrete_label_mismatch",
            label_transport_cost=float(kappa),
            parameter_domain=domain,
            support_manifest=class_support,
            confidence_failure=delta_eff,
            tau_cert=tau_certificate,
            gamma_ramp=gamma,
        )
        rows.append(row)
        json_records.append({
            "row": row,
            "task_definition": task_definition.to_json_dict(),
            "task_definition_hash": task_definition.content_hash(),
            "support": class_support.to_json_dict(),
            "parameter_domain": domain.to_json_dict(),
            "provenance": asdict(data.provenance),
            "pafo_certificate": pafo_cert.to_dict(),
            "dualcore_certificate": dual_cert.to_dict(),
            "mro_certificate": mro_cert.to_dict(),
            "full_cvxpy_model": full_model.to_dict(),
            "pafo_mean_task_conversion": pafo_mean_task.to_dict(),
            "pafo_mean_score_conversion": pafo_mean_score.to_dict(),
            "gao_mean_certificate": gao_mean.to_dict(),
            "gao_score_mean_certificate": gao_score_mean.to_dict(),
            "gao_ramp_certificate": gao_ramp.to_dict(),
            "drlr_fit": None if drlr_result is None else {
                "lambda_opt": drlr_result.lambda_opt,
                "robust_objective_upper": drlr_result.robust_objective_upper,
                "robust_objective_lower": drlr_result.robust_objective_lower,
                "certified_full_gap": drlr_result.certified_full_gap,
                "status": drlr_result.status,
                "diagnostics": drlr_result.diagnostics,
            },
            "drlr_gao_mean_certificate": drlr_gao_mean.to_dict(),
            "drlr_gao_ramp_certificate": drlr_gao_ramp.to_dict(),
            "epi_fit": None if epi_result is None else {
                "lambda": epi_result.lam,
                "robust_objective_upper": epi_result.robust_objective_upper,
                "dual_lower_bound_cheap": epi_result.dual_lower_bound_cheap,
                "empirical_gap_bound": epi_result.empirical_gap_bound,
                "generic_rate_bound": epi_result.generic_rate_bound,
                "status": epi_result.status,
                "diagnostics": epi_result.diagnostics,
            },
            "epi_gao_mean_certificate": epi_gao_mean.to_dict(),
            "epi_gao_ramp_certificate": epi_gao_ramp.to_dict(),
        })
    csv_path = output_dir / "certificate_results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CERTIFICATE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    jsonl_path = output_dir / "certificate_results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in json_records:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    write_upstream_audit(Path("external_references/DRLR_NIPS2019_exp"), output_dir)
    write_epi_upstream_audit(Path("external_references/Incremental_DRSVM"), output_dir)
    with (output_dir / "drlr_outer_interval_trace.jsonl").open("w", encoding="utf-8") as f:
        for record in json_records:
            row = record["row"]
            diag = ((record.get("drlr_fit") or {}).get("diagnostics") or {})
            for trace in diag.get("outer_interval_trace", []) or []:
                payload = {"rho": row.get("rho"), **trace}
                f.write(json.dumps(payload, sort_keys=True) + "\n")
    with (output_dir / "drlr_inner_gap_trace.jsonl").open("w", encoding="utf-8") as f:
        for record in json_records:
            row = record["row"]
            diag = ((record.get("drlr_fit") or {}).get("diagnostics") or {})
            for trace in diag.get("inner_gap_trace", []) or []:
                payload = {"rho": row.get("rho"), **trace}
                f.write(json.dumps(payload, sort_keys=True) + "\n")
    assumption_path = output_dir / "drlr_theorem_assumption_audit.json"
    assumption_path.write_text(json.dumps({
        "paper": "Li, Huang, So, NeurIPS 2019",
        "mode": "fixed_penalty_theorem",
        "gamma": 1.0,
        "uses_ergodic_average": True,
        "rho_admm_condition": "rho_admm > (sqrt(3)+1)/(4N)",
        "adaptive_empirical_claims_paper_theorem": False,
        "objective_parity_with_pafo": model_key == "logistic",
    }, indent=2, sort_keys=True), encoding="utf-8")
    with (output_dir / "epi_drsvm_epoch_trace.jsonl").open("w", encoding="utf-8") as f:
        for record in json_records:
            row = record["row"]
            diag = ((record.get("epi_fit") or {}).get("diagnostics") or {})
            for trace in diag.get("epoch_trace", []) or []:
                payload = {"rho": row.get("rho"), **trace}
                f.write(json.dumps(payload, sort_keys=True) + "\n")
    (output_dir / "epi_drsvm_prox_trace.jsonl").write_text("", encoding="utf-8")
    (output_dir / "epi_drsvm_dual_certificate.json").write_text(json.dumps([
        {
            "rho": row.get("rho"),
            "cheap_dual_lower_bound": row.get("epi_objective_lower"),
            "empirical_gap_bound": row.get("epi_empirical_gap_bound"),
            "a_posteriori_empirical_gap_valid": row.get("epi_a_posteriori_empirical_gap_valid"),
        }
        for row in rows
    ], indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "epi_drsvm_theorem_assumption_audit.json").write_text(json.dumps({
        "paper": "Li, Chen, So, NeurIPS 2020",
        "mode": "EPI-ISG-L2-THEOREM",
        "batch_size": 1,
        "cyclic_fixed_order": True,
        "generic_schedule": "alpha_k = gamma / (N sqrt(k))",
        "paper_linear_rate_valid": False,
        "linear_rate_failure_reason": "BLR/strict-optimum and sharpness constants not certified",
        "objective_parity_with_pafo": model_key == "svm",
    }, indent=2, sort_keys=True), encoding="utf-8")
    bounds_long = output_dir / "certificate_bounds_long.csv"
    with bounds_long.open("w", newline="") as f:
        fieldnames = ["rho", "method", "subject", "quantity", "value", "status", "valid"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({"rho": row["rho"], "method": "PAFO", "subject": "pafo_model", "quantity": "p2l_tail", "value": row.get("pafo_bound", ""), "status": "", "valid": row.get("pafo_valid", "")})
            writer.writerow({"rho": row["rho"], "method": "Gao", "subject": "full_cvxpy_model", "quantity": "mean_loss", "value": row.get("gao_mean_bound", ""), "status": row.get("gao_mean_status", ""), "valid": row.get("gao_valid", "")})
            writer.writerow({"rho": row["rho"], "method": "Gao", "subject": "full_cvxpy_model", "quantity": "ramp_tail", "value": row.get("gao_ramp_bound", ""), "status": row.get("gao_ramp_status", ""), "valid": row.get("gao_valid", "")})
            writer.writerow({"rho": row["rho"], "method": "DRLR-LPADMM", "subject": "drlr_lpadmm_model", "quantity": "empirical_objective_gap", "value": row.get("drlr_certified_full_gap", ""), "status": row.get("drlr_status", ""), "valid": row.get("drlr_full_empirical_gap_certificate_valid", "")})
            writer.writerow({"rho": row["rho"], "method": "Gao", "subject": "drlr_lpadmm_model", "quantity": "mean_loss", "value": row.get("drlr_gao_mean_bound", ""), "status": row.get("drlr_gao_mean_status", ""), "valid": row.get("drlr_valid", "")})
            writer.writerow({"rho": row["rho"], "method": "Gao", "subject": "drlr_lpadmm_model", "quantity": "ramp_tail", "value": row.get("drlr_gao_ramp_bound", ""), "status": row.get("drlr_gao_ramp_status", ""), "valid": row.get("drlr_valid", "")})
            writer.writerow({"rho": row["rho"], "method": "EPI-DRSVM", "subject": "epi_drsvm_model", "quantity": "generic_rate_bound", "value": row.get("epi_generic_rate_bound", ""), "status": row.get("epi_status", ""), "valid": row.get("epi_paper_generic_rate_valid", "")})
            writer.writerow({"rho": row["rho"], "method": "EPI-DRSVM", "subject": "epi_drsvm_model", "quantity": "empirical_objective_gap", "value": row.get("epi_empirical_gap_bound", ""), "status": row.get("epi_status", ""), "valid": row.get("epi_a_posteriori_empirical_gap_valid", "")})
            writer.writerow({"rho": row["rho"], "method": "Gao", "subject": "epi_drsvm_model", "quantity": "mean_loss", "value": row.get("epi_gao_mean_bound", ""), "status": row.get("epi_gao_mean_status", ""), "valid": row.get("epi_valid", "")})
            writer.writerow({"rho": row["rho"], "method": "Gao", "subject": "epi_drsvm_model", "quantity": "ramp_tail", "value": row.get("epi_gao_ramp_bound", ""), "status": row.get("epi_gao_ramp_status", ""), "valid": row.get("epi_valid", "")})
    _write_bound_comparison_outputs(rows, output_dir)
    print(f"Wrote certificate CSV: {csv_path}")
    print(f"Wrote certificate JSONL: {jsonl_path}")
    return rows


def run_certificate_experiment(cfg: dict[str, Any], rho_override: list[float] | None = None) -> list[dict[str, Any]]:
    cfg = normalize_config(cfg)
    if cfg["model"]["name"] in {"svm", "logistic"}:
        return _run_certificate_classification_experiment(cfg, rho_override)
    if cfg["model"]["name"] not in {"eps_regression", "huber_regression"}:
        raise ValueError(f"Certificate runner does not support model {cfg['model']['name']!r}.")
    cert_cfg = dict(cfg.get("certificate_track", {}) or {})
    cert_cfg.setdefault("output_dir", f"results/certified_benchmark_bounds/{cfg['experiment']['name']}")
    cfg = dict(cfg)
    cfg["certificate_track"] = cert_cfg
    clean_cfg = json.loads(json.dumps(cfg))
    clean_cfg["_track"] = "clean_certificate"
    clean_cfg.setdefault("dataset", {})
    clean_cfg["dataset"]["attack"] = {"mode": "clean"}
    if cert_cfg.get("hyperparameters"):
        clean_cfg["hyperparameters"] = _deep_update(clean_cfg.get("hyperparameters", {}) or {}, cert_cfg["hyperparameters"])
    manifests = calibrate_domains_for_config(clean_cfg, rho_override)
    _write_cap_calibration_report(manifests, Path("."))
    data = load_clean_certificate_regression_data(clean_cfg)
    spec = spec_from_config(clean_cfg)
    mro_cluster, mro_distortion = _prepare_mro_regression_cluster(clean_cfg, data)
    confidence = ConfidencePlan(
        total_delta=float(cert_cfg.get("delta", 0.05)),
        mode=str(cert_cfg.get("confidence_mode", "marginal")),
        num_claims=int(cert_cfg.get("num_claims", 1)),
    )
    delta_eff = confidence.effective_delta()
    gamma = float(cert_cfg.get("ramp_width", 0.1))
    lambda_cap = cert_cfg.get("lambda_cap", "")
    output_dir = Path(cert_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []
    deviations = [
        "clean-certificate empirical DUALCORE/MRO CVX solves enforce configured compact caps; PAFO is audited against the same domain and fails closed if outside it",
        "MRO population certificate uses deterministic support-diameter base Wasserstein containment radius",
        "Gao certificate subject is Full-CVXPy at the displayed theorem radius, not PAFO",
        "DUALCORE theorem construction is fail-closed unless proof constants/H_lower are instantiated",
    ]
    for rho in rho_values_from_config(clean_cfg, rho_override):
        start = time.perf_counter()
        manifest = manifests[float(rho)]
        run_cfg = _with_domain_manifest(_apply_rho_overrides(clean_cfg, rho), manifest)
        parameter_radius = float(manifest.theta_radius or run_cfg.get("certificate_track", {}).get("parameter_radius", 10.0))
        tau_nominal = _derive_tau(_hp_for_rho(run_cfg, rho), run_cfg.get("hyperparameters", {}).get("tau_score", 1.0), task=spec.model_key, delta=float(run_cfg["model"].get("delta", run_cfg["model"].get("epsilon", 1.0))))
        tau_certificate = float(tau_nominal)
        try:
            beta, bias, selected, _objective, stats, pafo_time, pafo_eval = _run_pafo_regression(run_cfg, data, spec, rho)
        except Exception as exc:
            row = _invalid_pafo_row(
                clean_cfg=run_cfg,
                data=data,
                spec=spec,
                rho=rho,
                tau_nominal=tau_nominal,
                tau_certificate=tau_certificate,
                gamma=gamma,
                parameter_radius=parameter_radius,
                lambda_cap=lambda_cap,
                reason=f"PAFO certificate training failed: {type(exc).__name__}: {exc}",
                elapsed=time.perf_counter() - start,
                deviations=deviations,
            )
            rows.append(row)
            lambda_cap_value = None if lambda_cap in ("", None) else float(lambda_cap)
            failed_domain = parameter_domain_manifest(
                parameter_dimension=data.bundle.d + 1,
                parameter_radius=parameter_radius,
                lambda_cap=lambda_cap_value,
                theta=None,
                chosen_from="pilot",
            )
            json_records.append({
                "row": row,
                "support": data.support.to_json_dict(),
                "parameter_domain": failed_domain.to_json_dict(),
                "provenance": asdict(data.provenance),
            })
            continue
        theta_norm = float(np.linalg.norm(np.r_[beta, bias]))
        domain_feasible, domain_failure_reason, cert_boundary_ratio, boundary_warning, boundary_hit = _regression_domain_check(beta, bias, manifest)
        if not domain_feasible:
            stats.certified_run = False
        lambda_cap_value = None if lambda_cap in ("", None) else float(lambda_cap)
        domain = parameter_domain_manifest(
            parameter_dimension=data.bundle.d + 1,
            parameter_radius=parameter_radius,
            lambda_cap=lambda_cap_value,
            theta=np.r_[beta, bias],
            chosen_from="pilot",
        )
        full_model = _certified_regression_full_model(
            load_kernel(spec.model_key), spec, data, run_cfg, rho, parameter_radius
        )
        if not full_model.valid or full_model.parameters is None:
            gao_mean = _invalid_theorem_bound(
                method="Gao",
                task=spec.model_key,
                theorem_quantity="original_expected_regression_loss",
                subject_model="full_cvxpy_model",
                status="solver_invalid",
                event="E_P[loss(theta,Z)]",
                reason=full_model.failure_reason or "Full-CVXPy regression model is invalid.",
                confidence_failure=delta_eff,
            )
            gao_ramp = _invalid_theorem_bound(
                method="Gao",
                task=spec.model_key,
                theorem_quantity="pafo_aligned_ramp_tail_probability",
                subject_model="full_cvxpy_model",
                status="solver_invalid",
                event="P(pafo_score(theta,Z) > tau_certificate)",
                reason=full_model.failure_reason or "Full-CVXPy regression model is invalid.",
                confidence_failure=delta_eff,
            )
        else:
            beta_full = np.asarray(full_model.parameters["beta"], dtype=np.float64)
            bias_full = float(full_model.parameters["bias"])
            cert_losses = spec.nominal_loss(beta_full, bias_full, data.bundle.X_train, data.bundle.y_train)
            cert_scores = spec.pafo_score(beta_full, bias_full, data.bundle.X_train, data.bundle.y_train)
            gao_mean = gao_theorem_bound(
                method="Gao",
                task=spec.model_key,
                theorem_quantity="original_expected_regression_loss",
                subject_model="full_cvxpy_model",
                empirical_mean=float(np.mean(cert_losses)),
                n=data.bundle.n_train,
                delta_eff=delta_eff,
                support=data.support,
                parameter_dimension=data.bundle.d + 1,
                parameter_radius=parameter_radius,
                lipschitz_z=spec.loss_lipschitz_bound(beta_full, data.support),
                chi_param_bar=spec.envelope_bound(data.support),
                event="E_P[loss(theta,Z)]",
                probability=False,
            )
            gao_ramp = gao_theorem_bound(
                method="Gao",
                task=spec.model_key,
                theorem_quantity="pafo_aligned_ramp_tail_probability",
                subject_model="full_cvxpy_model",
                empirical_mean=float(np.mean(ramp_values(cert_scores, tau_certificate, gamma))),
                n=data.bundle.n_train,
                delta_eff=delta_eff,
                support=data.support,
                parameter_dimension=data.bundle.d + 1,
                parameter_radius=parameter_radius,
                lipschitz_z=spec.score_lipschitz_bound(beta_full, data.support) * ramp_lipschitz(gamma),
                chi_param_bar=spec.score_envelope_bound(data.support) * ramp_lipschitz(gamma),
                event="P(pafo_score(theta,Z) > tau_certificate)",
                probability=True,
            )
        dual_emp = _run_dualcore_empirical(run_cfg, data, spec, rho)
        mro_emp, mro_distortion = _run_mro_empirical(run_cfg, data, spec, rho, mro_cluster, mro_distortion)
        mro_base_radius = deterministic_support_base_radius(data.support, delta_eff)
        radius_mro = float(mro_base_radius.radius + mro_distortion.cluster_radius)
        mro_model = _certified_mro_regression_model(run_cfg, data, spec, radius_mro, mro_cluster, parameter_radius)
        if not mro_model.valid or mro_model.parameters is None:
            mro_mean = _invalid_theorem_bound(
                method="MRO",
                task=spec.model_key,
                theorem_quantity="robust_expected_task_loss",
                subject_model="mro_theorem_radius_model",
                status="solver_invalid",
                event="E_P[loss(theta,Z)]",
                reason=mro_model.failure_reason or "MRO theorem-radius model is invalid.",
                confidence_failure=delta_eff,
            )
            mro_ramp = _invalid_theorem_bound(
                method="MRO",
                task=spec.model_key,
                theorem_quantity="pafo_aligned_ramp_tail_probability",
                subject_model="mro_theorem_radius_model",
                status="solver_invalid",
                event="P(pafo_score(theta,Z) > tau_certificate)",
                reason=mro_model.failure_reason or "MRO theorem-radius model is invalid.",
                confidence_failure=delta_eff,
            )
        else:
            mro_mean, mro_ramp = mro_regression_bounds(
                task=spec.model_key,
                Xbar=mro_cluster.centers[:, :-1],
                ybar=mro_cluster.centers[:, -1],
                weights=mro_cluster.weights,
                beta=np.asarray(mro_model.parameters["beta"], dtype=np.float64),
                bias=float(mro_model.parameters["bias"]),
                loss_parameter=float(run_cfg["model"].get("delta", run_cfg["model"].get("epsilon", 1.0))),
                tau_cert=tau_certificate,
                gamma_ramp=gamma,
                base_radius=mro_base_radius,
                clustering=mro_distortion,
            )
        pafo_cert = _pafo_certificate_result(
            data.bundle.n_train,
            int(selected.size),
            delta_eff,
            bool(getattr(stats, "p2l_stop_satisfied", False)) and bool(getattr(stats, "certified_run", False)),
            stats,
        )
        pafo_task_max = regression_global_maximum(
            spec=spec,
            beta=beta,
            bias=bias,
            support=data.support,
            target_quantity="original_task_loss",
        )
        pafo_score_max = regression_global_maximum(
            spec=spec,
            beta=beta,
            bias=bias,
            support=data.support,
            target_quantity="pafo_active_score",
        )
        pafo_mean_task = convert_p2l_tail_to_mean(
            tail_result=pafo_cert,
            target_maximum=pafo_task_max,
            tau_cert=tau_certificate,
            task=spec.model_key,
            rho=float(rho),
            subject_model="pafo_model",
            target_quantity="original_task_loss",
        )
        pafo_mean_score = convert_p2l_tail_to_mean(
            tail_result=pafo_cert,
            target_maximum=pafo_score_max,
            tau_cert=tau_certificate,
            task=spec.model_key,
            rho=float(rho),
            subject_model="pafo_model",
            target_quantity="pafo_active_score",
        )
        if full_model.valid and full_model.parameters is not None:
            full_task_max = regression_global_maximum(
                spec=spec,
                beta=np.asarray(full_model.parameters["beta"], dtype=np.float64),
                bias=float(full_model.parameters["bias"]),
                support=data.support,
                target_quantity="original_task_loss",
            )
        else:
            full_task_max = regression_global_maximum(
                spec=spec,
                beta=np.zeros(data.bundle.d, dtype=np.float64),
                bias=0.0,
                support=data.support,
                target_quantity="original_task_loss",
            )
        full_score_max = full_task_max
        if mro_model.valid and mro_model.parameters is not None:
            mro_task_max = regression_global_maximum(
                spec=spec,
                beta=np.asarray(mro_model.parameters["beta"], dtype=np.float64),
                bias=float(mro_model.parameters["bias"]),
                support=data.support,
                target_quantity="original_task_loss",
            )
        else:
            mro_task_max = regression_global_maximum(
                spec=spec,
                beta=np.zeros(data.bundle.d, dtype=np.float64),
                bias=0.0,
                support=data.support,
                target_quantity="original_task_loss",
            )
        mro_score_max = mro_task_max
        gao_mean_task_fields = _support_capped_row_fields("gao_mean_task", gao_mean.value, full_task_max)
        gao_mean_score_fields = _support_capped_row_fields("gao_mean_score", gao_mean.value, full_score_max)
        mro_mean_task_fields = _support_capped_row_fields("mro_mean_task", mro_mean.value, mro_task_max)
        mro_mean_score_fields = _support_capped_row_fields("mro_mean_score", mro_mean.value, mro_score_max)
        dual_theta_norm = dual_emp.get("theta_norm", "")
        mro_theta_norm = mro_emp.get("theta_norm", "")
        dual_cert = unavailable_dualcore_certificate(
            task=spec.model_key,
            event="uniform objective approximation over compact domain",
            reason="DUALCORE proof-constant instantiation and certified positive H_lower are not yet available for this task/run",
        )
        row = {
            "track": "clean_certificate",
            "task": data.bundle.task,
            "dataset": data.bundle.name,
            "model": spec.model_key,
            "seed": int(run_cfg["experiment"].get("seed", 0)),
            "rho": float(rho),
            "n_pilot": int(data.pilot_indices.size),
            "n_cert": int(data.bundle.n_train),
            "n_test": int(data.bundle.n_test),
            **_domain_row_fields(manifest, cert_boundary_ratio, boundary_warning, boundary_hit, domain_feasible, domain_failure_reason),
            "support_diameter": float(data.support.diameter),
            "parameter_radius": parameter_radius,
            "lambda_cap": lambda_cap,
            "parameter_dimension": domain.parameter_dimension,
            "theta_norm": domain.theta_norm if domain.theta_norm is not None else "",
            "parameter_boundary_hit": boundary_hit,
            "dualcore_theta_norm": dual_theta_norm,
            "dualcore_parameter_boundary_hit": _norm_boundary_hit(dual_theta_norm, parameter_radius),
            "mro_theta_norm": mro_theta_norm,
            "mro_parameter_boundary_hit": _norm_boundary_hit(mro_theta_norm, parameter_radius),
            "tau_nominal": tau_nominal,
            "tau_certificate": tau_certificate,
            "ramp_width": gamma,
            "model_subject": "pafo_model",
            "pafo_valid": pafo_cert.valid,
            "pafo_selected_size": int(selected.size),
            "pafo_bound": pafo_cert.value if pafo_cert.value is not None else "",
            **_mean_conversion_row_fields(pafo_mean_task, pafo_mean_score),
            "pafo_confidence": pafo_cert.confidence if pafo_cert.confidence is not None else "",
            "pafo_oracle_residual": float(getattr(stats, "avg_stationarity_residual", np.nan)),
            "pafo_bundle_gap": float(getattr(stats, "bundle_last_master_gap", np.nan)),
            "canonical_dualcore_size": int(dual_emp["size"]),
            "canonical_dualcore_empirical_full_objective": float(dual_emp["objective"]),
            "canonical_dualcore_time": float(dual_emp["time"]),
            "certified_dualcore_valid": dual_cert.valid,
            "certified_dualcore_epsilon": "",
            "certified_dualcore_confidence": "",
            "certified_dualcore_required_size": "",
            "certified_dualcore_factor": "",
            "certified_dualcore_failure_reason": dual_cert.failure_reason,
            "mro_valid": bool(mro_mean.valid and mro_ramp.valid),
            "mro_K": int(mro_emp["K"]),
            "mro_eta": float(mro_emp["eta"]),
            "mro_cluster_radius": float(mro_emp["cluster_radius"]),
            "mro_base_radius": float(mro_base_radius.radius),
            "mro_total_radius": float(radius_mro),
            "mro_mean_bound": mro_mean.value if mro_mean.value is not None else "",
            "mro_ramp_bound": mro_ramp.value if mro_ramp.value is not None else "",
            "mro_ramp_method": "kr_lipschitz_upper_deterministic_base_radius",
            "mro_confidence": "" if mro_mean.confidence_failure is None else 1.0 - float(mro_mean.confidence_failure),
            "mro_failure_reason": mro_mean.failure_reason or mro_ramp.failure_reason or "",
            "mro_mean_status": mro_mean.status,
            "mro_ramp_status": mro_ramp.status,
            "mro_ramp_uncapped": mro_ramp.uncapped_value if mro_ramp.uncapped_value is not None else "",
            **mro_mean_task_fields,
            **mro_mean_score_fields,
            "mro_time": float(mro_emp["time"]),
            "gao_valid": bool(gao_mean.valid and gao_ramp.valid),
            "gao_t1_constant": gao_mean.constants.get("tau_t1", ""),
            "gao_log_cover": gao_mean.constants.get("log_covering_number", ""),
            "gao_t": gao_mean.constants.get("confidence_t", ""),
            "gao_radius": gao_mean.radius if gao_mean.radius is not None else "",
            "gao_residual": gao_mean.residual if gao_mean.residual is not None else "",
            "gao_mean_bound": gao_mean.value if gao_mean.value is not None else "",
            "gao_ramp_bound": gao_ramp.value if gao_ramp.value is not None else "",
            "gao_confidence": "" if gao_mean.confidence_failure is None else 1.0 - float(gao_mean.confidence_failure),
            "gao_failure_reason": gao_mean.failure_reason or gao_ramp.failure_reason or "",
            "gao_mean_status": gao_mean.status,
            "gao_ramp_status": gao_ramp.status,
            "gao_ramp_uncapped": gao_ramp.uncapped_value if gao_ramp.uncapped_value is not None else "",
            "gao_subject": "full_cvxpy_model",
            **gao_mean_task_fields,
            **gao_mean_score_fields,
            "gao_mean_score_bound": gao_mean.value if gao_mean.value is not None else "",
            "test_mean_loss": pafo_eval["test_mean_loss"],
            "test_tail_frequency": pafo_eval["test_tail_frequency"],
            "test_ramp_mean": pafo_eval["test_ramp_mean"],
            "test_rmse": pafo_eval["test_rmse"],
            "pafo_time": pafo_time,
            "dualcore_test_rmse": float(dual_emp["rmse"]),
            "mro_test_rmse": float(mro_emp["rmse"]),
            "pafo_beats_dualcore_rmse": bool(pafo_eval["test_rmse"] <= float(dual_emp["rmse"])),
            "pafo_beats_dualcore_runtime": bool(pafo_time < float(dual_emp["time"])),
            "pafo_beats_mro_rmse": bool(pafo_eval["test_rmse"] <= float(mro_emp["rmse"])),
            "pafo_beats_mro_runtime": bool(pafo_time < float(mro_emp["time"])),
            "certificate_compute_time": time.perf_counter() - start,
            "warnings": "; ".join([*pafo_mean_task.warnings, *pafo_mean_score.warnings, *mro_mean.warnings, *mro_ramp.warnings, *gao_mean.warnings, *gao_ramp.warnings]),
            "deviations": "; ".join(deviations),
        }
        task_definition = build_certificate_task_definition(
            data=data,
            model_key=spec.model_key,
            loss_name="epsilon_insensitive" if spec.model_key == "eps_regression" else "huber",
            loss_parameters={
                "epsilon" if spec.model_key == "eps_regression" else "delta": float(
                    run_cfg["model"].get("delta", run_cfg["model"].get("epsilon", 1.0))
                )
            },
            score_name="pafo_regression_loss_score",
            ground_metric="joint_l2",
            label_transport_cost=None,
            parameter_domain=domain,
            support_manifest=data.support,
            confidence_failure=delta_eff,
            tau_cert=tau_certificate,
            gamma_ramp=gamma,
        )
        rows.append(row)
        json_records.append({
            "row": row,
            "task_definition": task_definition.to_json_dict(),
            "task_definition_hash": task_definition.content_hash(),
            "support": data.support.to_json_dict(),
            "parameter_domain": domain.to_json_dict(),
            "provenance": asdict(data.provenance),
            "pafo_certificate": pafo_cert.to_dict(),
            "pafo_mean_task_conversion": pafo_mean_task.to_dict(),
            "pafo_mean_score_conversion": pafo_mean_score.to_dict(),
            "dualcore_certificate": dual_cert.to_dict(),
            "full_cvxpy_model": full_model.to_dict(),
            "mro_model": mro_model.to_dict(),
            "mro_mean_certificate": mro_mean.to_dict(),
            "mro_ramp_certificate": mro_ramp.to_dict(),
            "gao_mean_certificate": gao_mean.to_dict(),
            "gao_ramp_certificate": gao_ramp.to_dict(),
        })
    csv_path = output_dir / "certificate_results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CERTIFICATE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    jsonl_path = output_dir / "certificate_results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in json_records:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    _write_bound_comparison_outputs(rows, output_dir)
    print(f"Wrote certificate CSV: {csv_path}")
    print(f"Wrote certificate JSONL: {jsonl_path}")
    return rows
