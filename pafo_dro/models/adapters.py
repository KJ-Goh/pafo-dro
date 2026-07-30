from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from pafo_dro.baselines import full_bundle, mro
from pafo_dro.datasets import DatasetBundle, load_dataset
from pafo_dro.kernels import load_kernel
from pafo_dro.optimization.drlr_lpadmm import DRLREmpiricalConfig, solve_drlr_empirical
from pafo_dro.optimization.epi_drsvm import EpiDRSVMEmpiricalConfig, solve_epi_ippa, solve_epi_isg


def _stats_value(stats: object, *names: str, default: Any = 0.0) -> Any:
    for name in names:
        if hasattr(stats, name):
            return getattr(stats, name)
    return default


def _common_row(model: str, method: str, rho: float, data: DatasetBundle, stats: object) -> dict[str, Any]:
    batch_sizes = _stats_value(stats, "batch_sizes", default=[])
    trust_ratios = _stats_value(stats, "trust_ratios", default=[])
    construct_time = float(_stats_value(stats, "construct_time", default=0.0))
    if method == "dualcore_cvxpy" and construct_time <= 0.0:
        construct_time = float(_stats_value(stats, "score_time", default=0.0))
    anchor_time = float(_stats_value(stats, "anchor_time", default=0.0))
    anchor_solve_time = float(_stats_value(stats, "anchor_solve_time", default=anchor_time))
    layer_time = float(_stats_value(stats, "layer_time", default=0.0))
    solve_time = float(_stats_value(stats, "solve_time", default=0.0))
    total_time = float(_stats_value(stats, "total_time", default=0.0))
    dualcore_overhead = 0.0
    if method == "dualcore_cvxpy":
        dualcore_overhead = max(0.0, total_time - construct_time - solve_time)
    row = {
        "dataset": data.name,
        "task": data.task,
        "model": model,
        "method": method,
        "rho": float(rho),
        "N_train": data.n_train,
        "N_test": data.n_test,
        "d": data.d,
        "time_total": total_time,
        "time_construct": construct_time,
        "time_anchor": anchor_time,
        "time_layer": layer_time,
        "time_solve": solve_time,
        "time_coreset_construct": construct_time if method == "dualcore_cvxpy" else 0.0,
        "time_coreset_anchor": anchor_time if method == "dualcore_cvxpy" else 0.0,
        "time_coreset_anchor_solve": anchor_solve_time if method == "dualcore_cvxpy" else 0.0,
        "time_coreset_layer": layer_time if method == "dualcore_cvxpy" else 0.0,
        "time_weighted_solve": solve_time if method == "dualcore_cvxpy" else 0.0,
        "time_dualcore_overhead": dualcore_overhead,
        "time_score": float(_stats_value(stats, "score_time", "slack_time", default=0.0)),
        "time_select": float(_stats_value(stats, "select_time", default=0.0)),
        "time_polish": float(_stats_value(stats, "polish_time", default=0.0)),
        "time_ray": float(_stats_value(stats, "ray_time", default=0.0)),
        "solver": str(_stats_value(stats, "solver", "used_solver", default="")),
        "cvxpy_status": str(_stats_value(stats, "cvxpy_status", default="")),
        "outer_iters": int(_stats_value(stats, "outer_iters", default=0)),
        "solve_calls": int(_stats_value(stats, "solve_calls", default=0)),
        "avg_batch": float(np.mean(batch_sizes)) if batch_sizes else float(_stats_value(stats, "avg_batch", default=0.0)),
        "median_trust_ratio": float(np.median(trust_ratios)) if trust_ratios else float(_stats_value(stats, "median_trust_ratio", default=np.nan)),
        "avg_shock_fraction": float(_stats_value(stats, "avg_shock_fraction", default=np.nan)),
        "avg_stationarity_shock": float(_stats_value(stats, "avg_stationarity_shock", default=np.nan)),
        "max_stationarity_shock": float(_stats_value(stats, "max_stationarity_shock", default=np.nan)),
        "avg_stationarity_residual": float(_stats_value(stats, "avg_stationarity_residual", default=np.nan)),
        "stationarity_gate_failures": int(_stats_value(stats, "stationarity_gate_failures", default=0)),
        "avg_inner_steps": float(_stats_value(stats, "avg_inner_steps", default=np.nan)),
        "termination_reason": str(_stats_value(stats, "termination_reason", default="")),
        "p2l_stop_satisfied": bool(_stats_value(stats, "p2l_stop_satisfied", default=False)),
        "certified_run": bool(_stats_value(stats, "certified_run", default=False)),
        "correction_optimizer": str(_stats_value(stats, "correction_optimizer", default="")),
        "proximal_eta": float(_stats_value(stats, "proximal_eta", default=np.nan)),
        "bundle_serious_steps": int(_stats_value(stats, "bundle_serious_steps", default=0)),
        "bundle_null_steps": int(_stats_value(stats, "bundle_null_steps", default=0)),
        "bundle_iterations": int(_stats_value(stats, "bundle_iterations", default=0)),
        "bundle_master_iterations": int(_stats_value(stats, "bundle_master_iterations", default=0)),
        "bundle_exact_selected_evaluations": int(_stats_value(stats, "bundle_exact_selected_evaluations", default=0)),
        "bundle_transport_cuts": int(_stats_value(stats, "bundle_transport_cuts", default=0)),
        "bundle_transport_evaluations": int(_stats_value(stats, "bundle_transport_evaluations", default=0)),
        "bundle_master_failures": int(_stats_value(stats, "bundle_master_failures", default=0)),
        "bundle_oracle_gate_stalls": int(_stats_value(stats, "bundle_oracle_gate_stalls", default=0)),
        "bundle_final_size": int(_stats_value(stats, "bundle_final_size", default=0)),
        "bundle_last_master_gap": float(_stats_value(stats, "bundle_last_master_gap", default=np.nan)),
        "bundle_last_model_error": float(_stats_value(stats, "bundle_last_model_error", default=np.nan)),
        "bundle_last_displacement_norm": float(_stats_value(stats, "bundle_last_displacement_norm", default=np.nan)),
        "bundle_selected_eval_time": float(_stats_value(stats, "bundle_selected_eval_time", default=0.0)),
        "bundle_master_time": float(_stats_value(stats, "bundle_master_time", default=0.0)),
        "bundle_transport_time": float(_stats_value(stats, "bundle_transport_time", default=0.0)),
        "bundle_projection_time": float(_stats_value(stats, "bundle_projection_time", default=0.0)),
        "background_size": int(_stats_value(stats, "background_size", default=0)),
        "background_overlap": int(_stats_value(stats, "background_overlap", default=0)),
        "background_only_size": int(_stats_value(stats, "background_only_size", default=0)),
        "effective_size": int(_stats_value(stats, "effective_size", default=0)),
        "effective_ratio": float(_stats_value(stats, "effective_ratio", default=0.0)),
        "full_bundle_status": str(_stats_value(stats, "full_bundle_status", default="")),
        "full_bundle_target": float(_stats_value(stats, "full_bundle_target", default=np.nan)),
        "full_bundle_selected_size": int(_stats_value(stats, "full_bundle_selected_size", default=0)),
        "drlr_status": str(_stats_value(stats, "drlr_status", default="")),
        "drlr_valid": bool(_stats_value(stats, "drlr_valid", default=False)),
        "drlr_lambda": float(_stats_value(stats, "drlr_lambda", default=np.nan)),
        "drlr_objective_lower": float(_stats_value(stats, "drlr_objective_lower", default=np.nan)),
        "drlr_certified_full_gap": float(_stats_value(stats, "drlr_certified_full_gap", default=np.nan)),
        "drlr_outer_evaluations": int(_stats_value(stats, "drlr_outer_evaluations", default=0)),
        "drlr_inner_iterations": int(_stats_value(stats, "drlr_inner_iterations", default=0)),
        "drlr_beta_solves": int(_stats_value(stats, "drlr_beta_solves", default=0)),
        "drlr_primal_residual": float(_stats_value(stats, "drlr_primal_residual", default=np.nan)),
        "drlr_dual_residual": float(_stats_value(stats, "drlr_dual_residual", default=np.nan)),
        "drlr_beta_kkt_residual": float(_stats_value(stats, "drlr_beta_kkt_residual", default=np.nan)),
        "drlr_objective_parity_with_pafo": bool(_stats_value(stats, "drlr_objective_parity_with_pafo", default=False)),
        "drlr_paper_native_inner_theorem_valid": bool(_stats_value(stats, "drlr_paper_native_inner_theorem_valid", default=False)),
        "drlr_full_empirical_gap_certificate_valid": bool(_stats_value(stats, "drlr_full_empirical_gap_certificate_valid", default=False)),
        "epi_status": str(_stats_value(stats, "epi_status", default="")),
        "epi_valid": bool(_stats_value(stats, "epi_valid", default=False)),
        "epi_lambda": float(_stats_value(stats, "epi_lambda", default=np.nan)),
        "epi_objective_lower": float(_stats_value(stats, "epi_objective_lower", default=np.nan)),
        "epi_empirical_gap_bound": float(_stats_value(stats, "epi_empirical_gap_bound", default=np.nan)),
        "epi_generic_rate_bound": float(_stats_value(stats, "epi_generic_rate_bound", default=np.nan)),
        "epi_best_epoch": int(_stats_value(stats, "epi_best_epoch", default=0)),
        "epi_epochs_completed": int(_stats_value(stats, "epi_epochs_completed", default=0)),
        "epi_sample_updates": int(_stats_value(stats, "epi_sample_updates", default=0)),
        "epi_full_objective_evaluations": int(_stats_value(stats, "epi_full_objective_evaluations", default=0)),
        "epi_soc_projections": int(_stats_value(stats, "epi_soc_projections", default=0)),
        "epi_proximal_updates": int(_stats_value(stats, "epi_proximal_updates", default=0)),
        "epi_maximum_prox_kkt_residual": float(_stats_value(stats, "epi_maximum_prox_kkt_residual", default=np.nan)),
        "epi_maximum_feasibility_residual": float(_stats_value(stats, "epi_maximum_feasibility_residual", default=np.nan)),
        "epi_subgradient_bound_L": float(_stats_value(stats, "epi_subgradient_bound_L", default=np.nan)),
        "epi_paper_generic_rate_valid": bool(_stats_value(stats, "epi_paper_generic_rate_valid", default=False)),
        "epi_paper_linear_rate_valid": bool(_stats_value(stats, "epi_paper_linear_rate_valid", default=False)),
        "epi_a_posteriori_empirical_gap_valid": bool(_stats_value(stats, "epi_a_posteriori_empirical_gap_valid", default=False)),
        "epi_objective_parity_with_pafo": bool(_stats_value(stats, "epi_objective_parity_with_pafo", default=False)),
    }
    trace_rows = _stats_value(stats, "adaptive_trace", default=[])
    if trace_rows:
        row["_adaptive_trace_rows"] = list(trace_rows)
    return row


def _hyperparameters_for_rho(cfg: dict[str, Any], rho: float) -> dict[str, Any]:
    hp = dict(cfg.get("hyperparameters", {}))
    for key, override in cfg.get("rho_hyperparameters", {}).items():
        try:
            key_rho = float(key)
        except (TypeError, ValueError):
            continue
        if math.isclose(key_rho, float(rho), rel_tol=1e-9, abs_tol=1e-12):
            hp.update(override or {})
            break
    return hp


def _scale_grid(value: Any) -> list[float]:
    if value is None:
        return [1.0]
    if isinstance(value, dict):
        kind = value.get("type", "linspace")
        start = float(value.get("start", 1.0))
        stop = float(value.get("stop", 1.0))
        num = int(value.get("num", 1))
        if num <= 0:
            raise ValueError("margin_scale_grid.num must be positive.")
        if kind == "linspace":
            return [float(x) for x in np.linspace(start, stop, num)]
        if kind == "logspace":
            return [float(x) for x in np.logspace(start, stop, num)]
        raise ValueError(f"Unsupported margin_scale_grid type: {kind}")
    return [float(x) for x in value]


def _huber_loss_value(abs_residual: float, delta: float) -> float:
    r = float(abs_residual)
    d = float(delta)
    if r <= d:
        return 0.5 * r * r
    return d * r - 0.5 * d * d


def _derive_tau(hp: dict[str, Any], default: float, *, task: str, delta: float | None = None) -> float:
    policy = hp.get("tau_policy", {}) or {}
    kind = str(policy.get("type", "")).lower()
    if not kind:
        return float(default)
    if kind == "logistic_margin":
        margin = float(policy["minimum_margin"])
        if margin <= 0.0:
            raise ValueError("logistic_margin tau_policy requires a positive minimum_margin.")
        return float(np.log1p(np.exp(-margin)))
    if kind == "robust_slack":
        return float(policy["maximum_acceptable_slack"])
    if kind == "max_absolute_residual":
        if delta is None:
            raise ValueError("max_absolute_residual tau_policy requires a task delta.")
        r_max = float(policy["maximum_absolute_residual"])
        if task == "eps_regression":
            return float(max(0.0, r_max - float(delta)))
        if task == "huber_regression":
            return _huber_loss_value(r_max, float(delta))
    raise ValueError(f"Unsupported tau_policy for {task}: {kind}")


def _residual_budget_kwargs(hp: dict[str, Any]) -> dict[str, Any]:
    nested = hp.get("residual_budget", {}) or {}
    oracle = hp.get("oracle_safe_prefix", {}) or {}
    return {
        "residual_budget_target_fraction": hp.get("residual_budget_target_fraction", nested.get("target_residual_fraction", 0.35)),
        "residual_budget_min_shock_fraction": hp.get("residual_budget_min_shock_fraction", nested.get("min_shock_fraction", 0.03)),
        "residual_budget_allow_uncertified_growth": hp.get("residual_budget_allow_uncertified_growth", nested.get("allow_uncertified_growth", False)),
        "residual_budget_min_batch_if_certified": hp.get("residual_budget_min_batch_if_certified", nested.get("min_batch_if_certified", 1)),
        "residual_budget_max_batch_absolute": hp.get("residual_budget_max_batch_absolute", nested.get("max_batch_absolute", None)),
        "residual_budget_max_batch_fraction_remaining": hp.get("residual_budget_max_batch_fraction_remaining", nested.get("max_batch_fraction_remaining", None)),
        "residual_budget_shock_clip_eps": hp.get("residual_budget_shock_clip_eps", nested.get("numerical_eps", nested.get("shock_clip_eps", 1e-12))),
        "oracle_safe_initial_selected_size": oracle.get("initial_selected_size", hp.get("bootstrap_batch", 512)),
        "oracle_safe_initial_selection_strategy": oracle.get("initial_selection_strategy", "fixed_prefix"),
        "oracle_safe_residual_policy": oracle.get("residual_policy", "direct_gamma"),
        "oracle_safe_correction_residual_fraction": oracle.get("correction_residual_fraction", nested.get("target_residual_fraction", 0.35)),
        "oracle_safe_target_growth_batch": oracle.get("target_growth_batch", hp.get("bootstrap_batch", 512)),
        "oracle_safe_residual_schedule": oracle.get("residual_schedule", "constant"),
        "oracle_safe_invariant_tolerance": oracle.get("invariant_tolerance", nested.get("invariant_tolerance", 1e-9)),
    }


def _correction_optimizer_kwargs(hp: dict[str, Any]) -> dict[str, Any]:
    return {
        "correction_optimizer": hp.get("correction_optimizer", "projected_subgradient"),
        "proximal_bundle_config": hp.get("proximal_bundle", {}) or {},
    }


def _full_bundle_config(hp: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(hp.get("proximal_bundle", {}) or {})
    cfg.update(hp.get("full_bundle", {}) or {})
    return cfg


def _is_selected_prefix_preferent(hp: dict[str, Any]) -> bool:
    return str(hp.get("pafo_variant", "")).lower() == "selected_prefix_preferent"


def _is_oracle_safe_prefix(hp: dict[str, Any]) -> bool:
    return str(hp.get("pafo_batching", hp.get("batching_mode", ""))).lower() == "oracle_residual_budget_safe_prefix"


def _is_mro_method(method: str) -> bool:
    return str(method).lower().replace("_", "-") in {"mro-cvxpy", "mro-cvx-same-rho"}


def _is_full_bundle_method(method: str) -> bool:
    return str(method).lower().replace("_", "-") in {"full-bundle", "full-proximal-bundle"}


def _is_drlr_method(method: str) -> bool:
    return str(method).lower().replace("_", "-") in {"drlr-lpadmm", "drlr-lp-admm"}


def _is_epi_method(method: str) -> bool:
    return str(method).lower().replace("_", "-") in {"epi-ippa-l2", "epi-isg-l2", "epi-misg-l2", "epi-hybrid-l2", "epi-isg-l2-theorem"}


def _epi_stats(result: Any) -> SimpleNamespace:
    return SimpleNamespace(
        total_time=float(result.total_runtime_s),
        solve_time=float(result.runtime_training_s + result.runtime_optimization_certificate_s),
        outer_iters=int(result.epochs_completed),
        solve_calls=int(result.full_objective_evaluations),
        termination_reason=str(result.status),
        correction_optimizer="epi_drsvm",
        epi_status=str(result.status),
        epi_valid=bool(result.valid),
        epi_lambda=float(result.lam),
        epi_objective_lower=float(result.dual_lower_bound_cheap) if result.dual_lower_bound_cheap is not None else float("nan"),
        epi_empirical_gap_bound=float(result.empirical_gap_bound) if result.empirical_gap_bound is not None else float("nan"),
        epi_generic_rate_bound=float(result.generic_rate_bound) if result.generic_rate_bound is not None else float("nan"),
        epi_best_epoch=int(result.best_epoch),
        epi_epochs_completed=int(result.epochs_completed),
        epi_sample_updates=int(result.sample_updates),
        epi_full_objective_evaluations=int(result.full_objective_evaluations),
        epi_soc_projections=int(result.soc_projections),
        epi_proximal_updates=int(result.proximal_updates),
        epi_maximum_prox_kkt_residual=float(result.maximum_prox_kkt_residual) if result.maximum_prox_kkt_residual is not None else float("nan"),
        epi_maximum_feasibility_residual=float(result.maximum_feasibility_residual),
        epi_subgradient_bound_L=float(result.subgradient_bound_L) if result.subgradient_bound_L is not None else float("nan"),
        epi_paper_generic_rate_valid=bool(result.paper_generic_rate_valid),
        epi_paper_linear_rate_valid=bool(result.paper_linear_rate_valid),
        epi_a_posteriori_empirical_gap_valid=bool(result.a_posteriori_empirical_gap_valid),
        epi_objective_parity_with_pafo=bool(result.objective_parity_with_pafo),
    )


def _drlr_stats(result: Any) -> SimpleNamespace:
    return SimpleNamespace(
        total_time=float(result.total_runtime_s),
        solve_time=float(result.runtime_training_s + result.runtime_optimization_certificate_s),
        construct_time=0.0,
        outer_iters=int(result.outer_evaluations),
        solve_calls=int(result.outer_evaluations),
        avg_inner_steps=float(result.inner_iterations / max(result.outer_evaluations, 1)),
        termination_reason=str(result.status),
        correction_optimizer="drlr_lpadmm",
        drlr_status=str(result.status),
        drlr_valid=bool(result.valid),
        drlr_lambda=float(result.lambda_opt),
        drlr_objective_lower=float(result.robust_objective_lower) if result.robust_objective_lower is not None else float("nan"),
        drlr_certified_full_gap=float(result.certified_full_gap) if result.certified_full_gap is not None else float("nan"),
        drlr_outer_evaluations=int(result.outer_evaluations),
        drlr_inner_iterations=int(result.inner_iterations),
        drlr_beta_solves=int(result.beta_solves),
        drlr_primal_residual=float(result.final_primal_residual),
        drlr_dual_residual=float(result.final_dual_residual),
        drlr_beta_kkt_residual=float(result.final_beta_kkt_residual),
        drlr_objective_parity_with_pafo=bool(result.objective_parity_with_pafo),
        drlr_paper_native_inner_theorem_valid=bool(result.paper_native_inner_theorem_valid),
        drlr_full_empirical_gap_certificate_valid=bool(result.full_empirical_gap_certificate_valid),
    )


def _not_applicable_drlr_row(adapter: Any, data: DatasetBundle, rho: float) -> dict[str, Any]:
    stats = SimpleNamespace(
        total_time=0.0,
        termination_reason="not_applicable_model_specific",
        drlr_status="not_applicable_model_specific",
        drlr_valid=False,
        drlr_objective_parity_with_pafo=False,
    )
    row = _common_row(adapter.key, "DRLR-LPADMM", rho, data, stats)
    row.update({"objective": float("nan"), "train_objective": float("nan")})
    return row


def _not_applicable_epi_row(adapter: Any, data: DatasetBundle, rho: float) -> dict[str, Any]:
    stats = SimpleNamespace(
        total_time=0.0,
        termination_reason="not_applicable_model_specific",
        epi_status="not_applicable_model_specific",
        epi_valid=False,
        epi_objective_parity_with_pafo=False,
    )
    row = _common_row(adapter.key, "EPI-IPPA-L2", rho, data, stats)
    row.update({"objective": float("nan"), "train_objective": float("nan")})
    return row


def _mro_k_from_config(data: DatasetBundle, hp: dict[str, Any]) -> tuple[int, float]:
    nested = hp.get("mro", {}) or {}
    ratio = float(hp.get("mro_selected_main_ratio", nested.get("selected_main_ratio", 0.15)))
    if "mro_k" in hp:
        k = int(hp["mro_k"])
        ratio = float(k / data.n_train)
    else:
        k = mro.compute_k_from_ratio(data.n_train, ratio)
    return int(k), float(ratio)


def _mro_cluster_kwargs(cfg: dict[str, Any], hp: dict[str, Any]) -> dict[str, Any]:
    nested = hp.get("mro", {}) or {}
    return {
        "seed": int(cfg["experiment"].get("seed", 0)),
        "deterministic": bool(nested.get("deterministic_kmeans", True)),
        "exact_if_full": bool(nested.get("exact_if_full", True)),
        "n_init": int(nested.get("kmeans_n_init", 10)),
    }


def _certificate_domain_kwargs(cfg: dict[str, Any]) -> dict[str, float]:
    if cfg.get("_track") != "clean_certificate":
        return {}
    cert_cfg = cfg.get("certificate_track", {}) or {}
    if not cert_cfg:
        return {}
    out: dict[str, float] = {}
    if cert_cfg.get("w_radius") not in (None, ""):
        out["w_radius"] = float(cert_cfg["w_radius"])
    elif cert_cfg.get("parameter_radius") not in (None, ""):
        out["w_radius"] = float(cert_cfg["parameter_radius"])
    if cert_cfg.get("lambda_cap") not in (None, ""):
        out["lambda_cap"] = float(cert_cfg["lambda_cap"])
    return out


def _apply_mro_stats(row: dict[str, Any], stats: mro.MROStats) -> None:
    row.update({
        "mro_k": int(stats.mro_k),
        "mro_k_ratio": float(stats.mro_k_ratio),
        "mro_representation": stats.mro_representation,
        "mro_inertia": float(stats.inertia),
        "mro_distortion": float(stats.distortion),
        "mro_eta_p": float(stats.eta_p),
        "mro_eta_root": float(stats.eta_root),
        "mro_cluster_time": float(stats.construct_time),
        "mro_solve_time": float(stats.solve_time),
        "mro_epsilon_base_ek": float(stats.epsilon_base_ek),
        "mro_epsilon_cert": float(stats.epsilon_mro_cert),
        "mro_rho_cert": float(stats.rho_mro_cert),
        "mro_certificate_status": stats.mro_certificate_status,
        "mro_constants_provenance": stats.mro_constants_provenance,
        "mro_ek_regime": stats.mro_ek_regime,
    })


def _finalize_mro_stats(stats: mro.MROStats, cluster: mro.MROClusterResult, k_ratio: float, solve_time: float, solver: str, status: str, cert_fields: dict[str, Any]) -> None:
    stats.construct_time = float(cluster.cluster_time)
    stats.solve_time = float(solve_time)
    stats.total_time = float(cluster.cluster_time + solve_time)
    stats.solver = str(solver)
    stats.cvxpy_status = str(status)
    stats.inertia = float(cluster.inertia)
    stats.distortion = float(cluster.distortion)
    stats.mro_k = int(cluster.k)
    stats.mro_k_ratio = float(cluster.k / cluster.n_original)
    stats.mro_representation = str(cluster.representation)
    stats.eta_p = float(cert_fields.get("eta_p", np.nan))
    stats.eta_root = float(cert_fields.get("eta_root", np.nan))
    stats.epsilon_base_ek = float(cert_fields.get("epsilon_base_ek", np.nan))
    stats.epsilon_mro_cert = float(cert_fields.get("epsilon_mro_cert", np.nan))
    stats.rho_mro_cert = float(cert_fields.get("rho_mro_cert", np.nan))
    stats.mro_certificate_status = str(cert_fields.get("mro_certificate_status", ""))
    stats.mro_constants_provenance = str(cert_fields.get("mro_constants_provenance", ""))
    stats.mro_ek_regime = str(cert_fields.get("mro_ek_regime", ""))


def _mro_cache_key(data: DatasetBundle, representation: str, k: int, hp: dict[str, Any], cfg: dict[str, Any]) -> tuple[Any, ...]:
    nested = hp.get("mro", {}) or {}
    return (
        data.name,
        data.n_train,
        data.d,
        representation,
        int(k),
        int(cfg["experiment"].get("seed", 0)),
        bool(nested.get("deterministic_kmeans", True)),
        bool(nested.get("exact_if_full", True)),
        int(nested.get("kmeans_n_init", 10)),
    )


def _validate_empty_legacy_field(hp: dict[str, Any], name: str) -> None:
    if name not in hp:
        return
    value = hp.get(name)
    if value not in (None, [], (), "", 0, 0.0, False):
        raise ValueError(f"{name} is deprecated for selected_prefix_preferent PAFO.")


def _validate_selected_prefix_preferent(hp: dict[str, Any]) -> None:
    if not _is_selected_prefix_preferent(hp):
        return
    if str(hp.get("stop_rule", "max")).lower() != "max":
        raise ValueError("selected_prefix_preferent PAFO requires stop_rule: max.")
    for name in ("candidate_batch_sizes", "monitor_top_q", "perturbation_target", "pafo_perturbation_target"):
        _validate_empty_legacy_field(hp, name)
    if str(hp.get("bootstrap_strategy", "top_prefix")).lower() != "top_prefix":
        raise ValueError("selected_prefix_preferent PAFO requires top-prefix bootstrap.")
    if str(hp.get("warm_start_mode", "zero")).lower() not in ("zero", "fixed", "none"):
        raise ValueError("selected_prefix_preferent PAFO requires zero/fixed initialization.")
    if bool(hp.get("use_background_set", False)):
        raise ValueError("selected_prefix_preferent PAFO cannot use background sets.")
    if int(hp.get("background_size", 0) or 0) != 0:
        raise ValueError("selected_prefix_preferent PAFO requires background_size == 0.")
    if float(hp.get("representative_batch_fraction", 0.0) or 0.0) != 0.0:
        raise ValueError("selected_prefix_preferent PAFO requires representative_batch_fraction == 0.")
    if bool(hp.get("restore_prepolish_if_worse", False)):
        raise ValueError("selected_prefix_preferent PAFO cannot use validation-based restore.")
    if int(hp.get("prepolish_validation_size", 0) or 0) != 0:
        raise ValueError("selected_prefix_preferent PAFO cannot use pre-polish validation samples.")
    if _is_oracle_safe_prefix(hp):
        nested = hp.get("residual_budget", {}) or {}
        prohibited_top = (
            "shock_fraction",
            "shock_fraction_mode",
            "shock_fraction_min",
            "shock_fraction_max",
            "shock_residual_scale",
            "eta_grow",
            "batch_cap_init",
            "max_batch_absolute",
            "max_batch_fraction_of_T",
            "trust_eta_low",
            "trust_eta_high",
            "trust_shrink",
            "trust_grow",
        )
        prohibited_nested = (
            "min_shock_fraction",
            "allow_uncertified_growth",
            "min_batch_if_certified",
            "max_batch_fraction_remaining",
            "shock_clip_eps",
        )
        for name in prohibited_top:
            if name in hp:
                raise ValueError(f"{name} is incompatible with oracle_residual_budget_safe_prefix.")
        for name in prohibited_nested:
            if name in nested:
                raise ValueError(f"residual_budget.{name} is incompatible with oracle_residual_budget_safe_prefix.")
        if float(nested.get("target_residual_fraction", hp.get("residual_budget_target_fraction", 0.0))) < 0.0:
            raise ValueError("residual_budget.target_residual_fraction must be nonnegative.")
        if int(hp.get("J_max", 0) or 0) < 0:
            raise ValueError("J_max must be nonnegative.")
        if int(hp.get("residual_check_every", 1) or 1) < 1:
            raise ValueError("residual_check_every must be at least one.")
        if int(hp.get("polish_steps", hp.get("final_polish_steps", 0)) or 0) != 0:
            raise ValueError("oracle_residual_budget_safe_prefix requires zero final polish steps.")
        if int(hp.get("final_polish_steps", 0) or 0) != 0:
            raise ValueError("oracle_residual_budget_safe_prefix requires zero final polish steps.")
        if bool(hp.get("ray_polish", False)):
            raise ValueError("oracle_residual_budget_safe_prefix requires ray polish to be disabled.")


@dataclass
class BaseModelAdapter:
    key: str
    task: str
    module: Any
    _mro_cluster_cache: dict[tuple[Any, ...], mro.MROClusterResult] = field(default_factory=dict)

    def _cached_mro_cluster(self, data: DatasetBundle, representation_matrix: np.ndarray, representation: str, k: int, hp: dict[str, Any], cfg: dict[str, Any]) -> mro.MROClusterResult:
        key = _mro_cache_key(data, representation, k, hp, cfg)
        if key in self._mro_cluster_cache:
            return self._mro_cluster_cache[key]
        cluster = mro.mro_cluster_data(
            representation_matrix,
            k,
            representation=representation,
            **_mro_cluster_kwargs(cfg, hp),
        )
        self._mro_cluster_cache[key] = cluster
        return cluster

    @classmethod
    def create(cls, key: str) -> "BaseModelAdapter":
        model_cls = {
            "svm": SVMAdapter,
            "logistic": LogisticAdapter,
            "eps_regression": EpsilonRegressionAdapter,
            "huber_regression": HuberRegressionAdapter,
        }[key]
        model = model_cls(key=key, task=model_cls.task_name, module=load_kernel(key))
        if key == "eps_regression":
            model.dualcore_kind = "dualcore_epsilon_paper"
        if key == "huber_regression":
            model.dualcore_kind = "dualcore_huber_paper"
        return model

    def load_dataset(self, cfg: dict[str, Any]) -> DatasetBundle:
        raise NotImplementedError

    def run_method(self, method: str, data: DatasetBundle, rho: float, cfg: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


@dataclass
class SVMAdapter(BaseModelAdapter):
    task_name = "classification"

    def load_dataset(self, cfg: dict[str, Any]) -> DatasetBundle:
        return load_dataset(cfg)

    def _row(self, method: str, rho: float, data: DatasetBundle, w, lam, obj, stats, support=None, kappa: float = 0.5) -> dict[str, Any]:
        row = _common_row(self.key, method, rho, data, stats)
        support_size = data.n_train if support is None else len(support)
        row.update({
            "objective": float(obj),
            "train_objective": float(obj),
            "_w": np.asarray(w, dtype=np.float64).copy(),
            "_lambda": float(lam),
            "T_size": int(support_size),
            "T_ratio": float(support_size / data.n_train),
            "C_size": int(support_size if method == "dualcore_cvxpy" else 0),
            "C_ratio": float(support_size / data.n_train if method == "dualcore_cvxpy" else 0.0),
            "w_norm": float(np.linalg.norm(w)),
            "lambda": float(lam),
            "test_acc": float(np.mean(self.module.predict_linear(data.X_test, w) == data.y_test)),
            "test_err": float(np.mean(self.module.predict_linear(data.X_test, w) != data.y_test)),
            "test_union": float(self.module.union_metric(data.X_test, data.y_test, w)),
            "train_union": float(self.module.union_metric(data.X_train, data.y_train, w)),
        })
        return row

    def run_method(self, method: str, data: DatasetBundle, rho: float, cfg: dict[str, Any]) -> dict[str, Any]:
        kappa = cfg["model"].get("kappa", 0.5)
        solver = cfg["solver"].get("preference", "MOSEK")
        seed = cfg["experiment"].get("seed", 0)
        hp = _hyperparameters_for_rho(cfg, rho)
        domain_kwargs = _certificate_domain_kwargs(cfg)

        if _is_drlr_method(method):
            return _not_applicable_drlr_row(self, data, rho)

        if _is_epi_method(method):
            epi_cfg = EpiDRSVMEmpiricalConfig.from_dict(hp.get("epi_drsvm", {}) or {})
            if "isg" in str(method).lower() and "ippa" not in str(method).lower():
                result = solve_epi_isg(
                    data.X_train,
                    data.y_train,
                    rho_w=float(rho),
                    kappa_label=float(kappa),
                    config=epi_cfg,
                    theorem_mode=False,
                    X_test=data.X_test,
                    y_test=data.y_test,
                )
            else:
                result = solve_epi_ippa(
                    data.X_train,
                    data.y_train,
                    rho_w=float(rho),
                    kappa_label=float(kappa),
                    config=epi_cfg,
                    X_test=data.X_test,
                    y_test=data.y_test,
                )
            return self._row(result.method, rho, data, result.w, result.lam, result.robust_objective_upper, _epi_stats(result), np.arange(data.n_train), kappa)

        if method == "full_cvxpy":
            w, lam, obj, stats = self.module.solve_full_cvxpy(data.X_train, data.y_train, kappa, rho, solver_preference=solver, **domain_kwargs)
            return self._row(method, rho, data, w, lam, obj, stats, np.arange(data.n_train))

        if method == "dualcore_cvxpy":
            C, weights, construct_stats, info = self.module.make_paper_dualcore_svm_coreset(
                data.X_train, data.y_train, kappa=kappa, rho=rho,
                coreset_ratio=hp.get("coreset_ratio", 0.10), solver_preference=solver, seed=seed,
            )
            w, lam, _, solve_stats = self.module.solve_weighted_cvxpy(
                data.X_train[C], data.y_train[C], weights, kappa=kappa, rho=rho, solver_preference=solver, **domain_kwargs,
            )
            solve_stats.construct_time = construct_stats.construct_time
            solve_stats.total_time += construct_stats.construct_time
            solve_stats.anchor_time = info.get("anchor_solve_time", getattr(construct_stats, "anchor_time", 0.0))
            solve_stats.layer_time = info.get("layer_time", getattr(construct_stats, "layer_time", 0.0))
            obj = self.module.dro_objective_value(data.X_train, data.y_train, w, lam, kappa, rho)
            return self._row(method, rho, data, w, lam, obj, solve_stats, C)

        if method == "p2l_cvxpy":
            p2l_max_add = hp.get("p2l_max_add") or data.n_train
            w, lam, T, obj, stats = self.module.p2l_vanilla_cvxpy_rebuild_warmstart(
                data.X_train, data.y_train, kappa=kappa, rho=rho,
                tau=hp.get("tau", 1e-2), max_add=p2l_max_add,
                add_batch=hp.get("p2l_add_batch", 512), solver_preference=solver,
                stop_quantile=hp.get("stop_quantile", 0.995),
            )
            return self._row(method, rho, data, w, lam, obj, stats, T)

        if method == "pafo":
            _validate_selected_prefix_preferent(hp)
            proj_max_add = hp.get("proj_max_add") or data.n_train
            tau_pafo = _derive_tau(hp, hp.get("tau", 1e-2), task="svm")
            w, lam, T, obj, stats = self.module.p2l_projected_trust_region_batch_polished_T_only(
                data.X_train, data.y_train, kappa=kappa, rho=rho, tau=tau_pafo,
                max_add=proj_max_add, seed=seed,
                stop_quantile=hp.get("stop_quantile", 0.995),
                add_batch=hp.get("pafo_add_batch", 10),
                K_inner=hp.get("proj_K_inner", hp.get("K_inner", 30)),
                eta0=hp.get("proj_eta0", hp.get("eta0", 0.25)),
                recent_buffer=hp.get("proj_recent_buffer", 0),
                inner_batch_size=hp.get("inner_batch_size", 512),
                hard_step_prob=hp.get("hard_step_prob", 0.0),
                do_polish=hp.get("do_polish", int(hp.get("polish_steps", 3000) or 0) > 0),
                polish_steps=hp.get("polish_steps", 3000),
                polish_batch=hp.get("polish_batch", 512),
                polish_eta0=hp.get("polish_eta0", 0.05),
                candidate_batch_sizes=tuple(hp.get("candidate_batch_sizes", ())),
                bootstrap_outer_iters=hp.get("bootstrap_outer_iters", 8),
                bootstrap_batch=hp.get("bootstrap_batch", 8),
                bootstrap_min_T=hp.get("bootstrap_min_T", 512),
                batch_cap_init=hp.get("batch_cap_init", 16),
                max_batch_absolute=hp.get("max_batch_absolute", 128),
                max_batch_fraction_of_T=hp.get("max_batch_fraction_of_T", 0.25),
                trust_eta_low=hp.get("trust_eta_low", 0.25),
                trust_eta_high=hp.get("trust_eta_high", 0.75),
                trust_shrink=hp.get("trust_shrink", 0.5),
                trust_grow=hp.get("trust_grow", 1.5),
                alpha_low_rho=hp.get("alpha_low_rho", 0.10),
                alpha_mid_rho=hp.get("alpha_mid_rho", 0.15),
                alpha_high_rho=hp.get("alpha_high_rho", 0.25),
                rho_low_threshold=hp.get("rho_low_threshold", 1e-3),
                rho_mid_threshold=hp.get("rho_mid_threshold", 1e-2),
                pafo_tau_floor=hp.get("pafo_tau_floor", 1e-12),
                pafo_batching=hp.get("pafo_batching", hp.get("batching_mode", "objective_perturbation")),
                shock_fraction=hp.get("shock_fraction", 0.25),
                shock_fraction_mode=hp.get("shock_fraction_mode", "constant"),
                shock_fraction_min=hp.get("shock_fraction_min", 0.05),
                shock_fraction_max=hp.get("shock_fraction_max", 1.0),
                shock_residual_scale=hp.get("shock_residual_scale", 0.25),
                adaptive_c_sigma=hp.get("adaptive_c_sigma", hp.get("c_sigma", 0.5)),
                adaptive_s_min=hp.get("adaptive_s_min", hp.get("s_min", 0.05)),
                adaptive_s_max=hp.get("adaptive_s_max", hp.get("s_max", 0.5)),
                eta_grow=hp.get("eta_grow", 1.0),
                J_max=hp.get("J_max", hp.get("proj_K_inner", hp.get("K_inner", 30))),
                residual_check_every=hp.get("residual_check_every", 5),
                w_radius=domain_kwargs.get("w_radius"),
                lambda_cap=domain_kwargs.get("lambda_cap"),
                eval_full_objective=True,
                **_residual_budget_kwargs(hp),
                **_correction_optimizer_kwargs(hp),
            )
            if hp.get("margin_calibration", False):
                t0 = time.perf_counter()
                best = (float("inf"), float("inf"), 1.0, w, lam, obj)
                for scale in _scale_grid(hp.get("margin_scale_grid")):
                    if scale <= 0:
                        raise ValueError("margin_scale_grid values must be positive.")
                    w_scaled = w * scale
                    lam_scaled = lam * scale
                    train_union = float(self.module.union_metric(data.X_train, data.y_train, w_scaled))
                    scaled_obj = float(self.module.dro_objective_value(data.X_train, data.y_train, w_scaled, lam_scaled, kappa, rho))
                    candidate = (train_union, scaled_obj, float(scale), w_scaled, lam_scaled, scaled_obj)
                    if candidate[:3] < best[:3]:
                        best = candidate
                _, _, _, w, lam, obj = best
                calibration_time = time.perf_counter() - t0
                stats.total_time += calibration_time
                stats.slack_time += calibration_time
            return self._row(method, rho, data, w, lam, obj, stats, T)

        if _is_full_bundle_method(method):
            result = full_bundle.solve_svm_full_bundle(
                data.X_train,
                data.y_train,
                rho=float(rho),
                kappa=float(kappa),
                config=_full_bundle_config(hp),
                svm_module=self.module,
            )
            theta = result.theta
            row = self._row("full_bundle", rho, data, theta[:data.d], float(theta[data.d]), result.objective, result.stats, np.arange(data.n_train), kappa)
            return row

        if _is_mro_method(method):
            k, k_ratio = _mro_k_from_config(data, hp)
            A = mro.signed_feature_representation(data.X_train, data.y_train)
            cluster = self._cached_mro_cluster(data, A, "signed_features", k, hp, cfg)
            _, _, cert_fields = mro.maybe_compute_certificate(cfg, cluster, A)
            w, lam, clustered_obj, solve_time, used_solver, status = mro.solve_mro_svm_cvxpy(
                cluster.centers, cluster.weights, rho, kappa, solver_preference=solver, **domain_kwargs,
            )
            stats = mro.MROStats()
            _finalize_mro_stats(stats, cluster, k_ratio, solve_time, used_solver, status, cert_fields)
            full_obj = self.module.dro_objective_value(data.X_train, data.y_train, w, lam, kappa, rho)
            row = self._row(method, rho, data, w, lam, full_obj, stats, np.arange(cluster.k), kappa)
            row["mro_objective_clustered"] = float(clustered_obj)
            row["mro_objective_full_train"] = float(full_obj)
            _apply_mro_stats(row, stats)
            return row

        raise ValueError(f"Unknown method for SVM: {method}")


@dataclass
class LogisticAdapter(BaseModelAdapter):
    task_name = "classification"

    def load_dataset(self, cfg: dict[str, Any]) -> DatasetBundle:
        return load_dataset(cfg)

    def _row(self, method: str, rho: float, data: DatasetBundle, w, lam, obj, stats, support=None, kappa: float = 0.5) -> dict[str, Any]:
        support_size = data.n_train if support is None else len(support)
        row = _common_row(self.key, method, rho, data, stats)
        row.update({
            "objective": float(obj),
            "train_objective": float(obj),
            "_w": np.asarray(w, dtype=np.float64).copy(),
            "_lambda": float(lam),
            "T_size": int(support_size),
            "T_ratio": float(support_size / data.n_train),
            "C_size": int(support_size if method == "dualcore_cvxpy" else 0),
            "C_ratio": float(support_size / data.n_train if method == "dualcore_cvxpy" else 0.0),
            "w_norm": float(np.linalg.norm(w)),
            "lambda": float(lam),
            "test_acc": float(self.module.accuracy(data.X_test, data.y_test, w)),
            "test_logloss": float(self.module.standard_logloss(data.X_test, data.y_test, w)),
            "test_err": float(self.module.margin_violation_fraction(data.X_test, data.y_test, w, threshold=0.0)),
            "test_margin_lt1": float(self.module.margin_violation_fraction(data.X_test, data.y_test, w, threshold=1.0)),
            "test_robust_branch_frac": float(self.module.robust_branch_fraction(data.X_test, data.y_test, w, lam, kappa)),
        })
        return row

    def run_method(self, method: str, data: DatasetBundle, rho: float, cfg: dict[str, Any]) -> dict[str, Any]:
        kappa = cfg["model"].get("kappa", 0.5)
        solver = cfg["solver"].get("preference", "MOSEK")
        seed = cfg["experiment"].get("seed", 0)
        hp = _hyperparameters_for_rho(cfg, rho)
        max_active_ratio = hp.get("max_active_ratio", 0.30)
        max_add = hp.get("p2l_max_add", int(math.ceil(max_active_ratio * data.n_train)))
        domain_kwargs = _certificate_domain_kwargs(cfg)

        if method == "full_cvxpy":
            w, lam, obj, stats = self.module.solve_full_cvxpy(data.X_train, data.y_train, kappa, rho, solver_preference=solver, **domain_kwargs)
            return self._row(method, rho, data, w, lam, obj, stats, np.arange(data.n_train), kappa)

        if method == "dualcore_cvxpy":
            C, weights, construct_stats, _ = self.module.make_paper_dualcore_logistic_coreset(
                data.X_train, data.y_train, kappa, rho, hp.get("coreset_ratio", 0.10), solver_preference=solver, seed=seed,
            )
            w, lam, _, solve_stats = self.module.solve_weighted_cvxpy(
                data.X_train[C], data.y_train[C], weights, kappa, rho, solver_preference=solver, **domain_kwargs,
            )
            solve_stats.construct_time = construct_stats.construct_time
            solve_stats.anchor_time = construct_stats.anchor_time
            solve_stats.layer_time = construct_stats.layer_time
            solve_stats.total_time += construct_stats.construct_time
            obj = self.module.logistic_dro_objective(data.X_train, data.y_train, w, lam, kappa, rho)
            return self._row(method, rho, data, w, lam, obj, solve_stats, C, kappa)

        if method == "p2l_cvxpy":
            w, lam, T, obj, stats = self.module.p2l_cvxpy_logistic(
                data.X_train, data.y_train, kappa, rho,
                tau=hp.get("tau", 1e-3), add_batch=hp.get("p2l_add_batch", 512),
                max_add=max_add, max_active_ratio=max_active_ratio,
                score_mode=hp.get("logit_score_mode", "branch_grad"),
                stop_quantile=hp.get("stop_quantile", 0.995),
                solver_preference=solver, seed=seed,
            )
            return self._row(method, rho, data, w, lam, obj, stats, T, kappa)

        if method == "pafo":
            _validate_selected_prefix_preferent(hp)
            tau_pafo = _derive_tau(hp, hp.get("tau", 1e-3), task="logistic")
            w, lam, T, obj, stats = self.module.p2l_projected_trust_region_logistic(
                data.X_train, data.y_train, kappa, rho, seed=seed,
                tau=tau_pafo, stop_quantile=hp.get("stop_quantile", 0.995),
                max_add=max_add, max_active_ratio=max_active_ratio,
                score_mode=hp.get("logit_score_mode", "branch_grad"),
                K_inner=hp.get("K_inner", 30), eta0=hp.get("eta0", 0.25),
                inner_batch_size=hp.get("inner_batch_size", 512),
                candidate_batch_sizes=tuple(hp.get("candidate_batch_sizes", ())),
                batch_cap_init=hp.get("batch_cap_init", 512),
                max_batch_absolute=hp.get("max_batch_absolute", 1024),
                trust_eta_low=hp.get("trust_eta_low", 0.25),
                trust_eta_high=hp.get("trust_eta_high", 0.75),
                trust_shrink=hp.get("trust_shrink", 0.5),
                trust_grow=hp.get("trust_grow", 1.5),
                bootstrap_outer_iters=hp.get("bootstrap_outer_iters", 1),
                bootstrap_batch=hp.get("bootstrap_batch", 512),
                final_polish_steps=hp.get("final_polish_steps", 1000),
                final_polish_batch=hp.get("final_polish_batch", 1024),
                final_polish_eta0=hp.get("final_polish_eta0", 0.05),
                ray_polish=hp.get("ray_polish", False),
                ray_polish_alpha_max=hp.get("ray_polish_alpha_max", 100.0),
                ray_polish_tol=hp.get("ray_polish_tol", 1e-4),
                ray_polish_outer_iter=hp.get("ray_polish_outer_iter", 60),
                ray_polish_inner_iter=hp.get("ray_polish_inner_iter", 50),
                warm_start_mode=hp.get("warm_start_mode", "zero"),
                warm_start_steps=hp.get("warm_start_steps", 250),
                warm_start_lr=hp.get("warm_start_lr", 0.25),
                bootstrap_strategy=hp.get("bootstrap_strategy", "top_prefix"),
                perturbation_target=hp.get("perturbation_target", None),
                pafo_alpha=hp.get("pafo_alpha", 0.10),
                pafo_tau_floor=hp.get("pafo_tau_floor", 1e-12),
                max_batch_fraction_of_T=hp.get("max_batch_fraction_of_T", 0.25),
                selected_trust_eps=hp.get("selected_trust_eps", 1e-12),
                stop_rule=hp.get("stop_rule", "max"),
                pafo_batching=hp.get("pafo_batching", hp.get("batching_mode", "objective_perturbation")),
                shock_fraction=hp.get("shock_fraction", 0.25),
                adaptive_c_sigma=hp.get("adaptive_c_sigma", hp.get("c_sigma", 0.5)),
                adaptive_s_min=hp.get("adaptive_s_min", hp.get("s_min", 0.05)),
                adaptive_s_max=hp.get("adaptive_s_max", hp.get("s_max", 0.5)),
                eta_grow=hp.get("eta_grow", 1.0),
                J_max=hp.get("J_max", hp.get("K_inner", 30)),
                residual_check_every=hp.get("residual_check_every", 5),
                w_radius=domain_kwargs.get("w_radius"),
                lambda_cap=domain_kwargs.get("lambda_cap"),
                **_residual_budget_kwargs(hp),
                **_correction_optimizer_kwargs(hp),
            )
            return self._row(method, rho, data, w, lam, obj, stats, T, kappa)

        if _is_full_bundle_method(method):
            result = full_bundle.solve_logistic_full_bundle(
                data.X_train,
                data.y_train,
                rho=float(rho),
                kappa=float(kappa),
                config=_full_bundle_config(hp),
                logistic_module=self.module,
            )
            theta = result.theta
            row = self._row("full_bundle", rho, data, theta[:data.d], float(theta[data.d]), result.objective, result.stats, np.arange(data.n_train), kappa)
            return row

        if _is_drlr_method(method):
            drlr_cfg = DRLREmpiricalConfig.from_dict(hp.get("drlr_lpadmm", {}) or {})
            result = solve_drlr_empirical(
                data.X_train,
                data.y_train,
                rho_w=float(rho),
                kappa_label=float(kappa),
                config=drlr_cfg,
                X_test=data.X_test,
                y_test=data.y_test,
            )
            return self._row(
                "DRLR-LPADMM",
                rho,
                data,
                result.beta,
                result.lambda_opt,
                result.robust_objective_upper,
                _drlr_stats(result),
                np.arange(data.n_train),
                kappa,
            )

        if _is_epi_method(method):
            return _not_applicable_epi_row(self, data, rho)

        if _is_mro_method(method):
            k, k_ratio = _mro_k_from_config(data, hp)
            A = mro.signed_feature_representation(data.X_train, data.y_train)
            cluster = self._cached_mro_cluster(data, A, "signed_features", k, hp, cfg)
            _, _, cert_fields = mro.maybe_compute_certificate(cfg, cluster, A)
            w, lam, clustered_obj, solve_time, used_solver, status = mro.solve_mro_logistic_cvxpy(
                cluster.centers, cluster.weights, rho, kappa, solver_preference=solver, **domain_kwargs,
            )
            stats = mro.MROStats()
            _finalize_mro_stats(stats, cluster, k_ratio, solve_time, used_solver, status, cert_fields)
            full_obj = self.module.logistic_dro_objective(data.X_train, data.y_train, w, lam, kappa, rho)
            row = self._row(method, rho, data, w, lam, full_obj, stats, np.arange(cluster.k), kappa)
            row["mro_objective_clustered"] = float(clustered_obj)
            row["mro_objective_full_train"] = float(full_obj)
            _apply_mro_stats(row, stats)
            return row

        raise ValueError(f"Unknown method for logistic: {method}")


@dataclass
class RegressionAdapter(BaseModelAdapter):
    task_name = "regression"
    dualcore_kind: str = ""
    pafo_label: str = ""

    def load_dataset(self, cfg: dict[str, Any]) -> DatasetBundle:
        return load_dataset(cfg)

    def _row(self, method: str, rho: float, data: DatasetBundle, beta, bias, obj, stats, support, eval_dict) -> dict[str, Any]:
        support_size = data.n_train if support is None else len(support)
        row = _common_row(self.key, method, rho, data, stats)
        row.update({
            "objective": float(obj),
            "train_objective": float(obj),
            "T_size": int(support_size),
            "T_ratio": float(support_size / data.n_train),
            "C_size": int(support_size if method == "dualcore_cvxpy" else 0),
            "C_ratio": float(support_size / data.n_train if method == "dualcore_cvxpy" else 0.0),
            "effective_size": int(_stats_value(stats, "effective_size", default=support_size) or support_size),
            "effective_ratio": float(_stats_value(stats, "effective_ratio", default=support_size / data.n_train)),
            "beta_norm": float(np.linalg.norm(beta)),
            "test_rmse": float(eval_dict["rmse_test_std"]),
            "test_rmse_orig": float(eval_dict["rmse_test_orig"]),
            "test_mae": float(eval_dict["mae_test_std"]),
            "test_mae_orig": float(eval_dict["mae_test_orig"]),
            "test_r2": float(eval_dict["r2_test"]),
            "test_tube_violation_frac": float(eval_dict.get("tube_violation_frac_test", np.nan)),
            "test_tail_frac": float(eval_dict.get("tail_frac_test", np.nan)),
        })
        return row

    def run_method(self, method: str, data: DatasetBundle, rho: float, cfg: dict[str, Any]) -> dict[str, Any]:
        hp = _hyperparameters_for_rho(cfg, rho)
        solver = cfg["solver"].get("preference", "MOSEK")
        seed = cfg["experiment"].get("seed", 0)
        delta = cfg["model"].get("delta", cfg["model"].get("epsilon", 1.0))
        l2 = cfg["model"].get("l2", 1e-8)
        cert_cfg = cfg.get("certificate_track", {}) or {}
        theta_radius_value = cert_cfg.get("theta_radius", cert_cfg.get("parameter_radius")) if cfg.get("_track") == "clean_certificate" else None
        theta_radius = None if theta_radius_value in (None, "") else float(theta_radius_value)

        if _is_drlr_method(method):
            return _not_applicable_drlr_row(self, data, rho)
        if _is_epi_method(method):
            return _not_applicable_epi_row(self, data, rho)

        if method == "full_cvxpy":
            beta, bias, obj, stats = self.module.full_robust_regression_cvxpy(
                data.X_train, data.y_train, rho, delta, l2=l2, solver_preference=solver,
                theta_radius=theta_radius,
            )
            ev = self.module.evaluate_regression(data.X_train, data.y_train, data.X_test, data.y_test, beta, bias, data.y_scaler, delta=delta)
            return self._row(method, rho, data, beta, bias, obj, stats, np.arange(data.n_train), ev)

        if method == "dualcore_cvxpy":
            beta, bias, C, weights, obj, stats = self.module.weighted_coreset_cvxpy_baseline(
                data.X_train, data.y_train, rho=rho, delta=delta,
                coreset_ratio=hp.get("coreset_ratio", 0.10),
                coreset_kind=self.dualcore_kind,
                seed=seed, l2=l2, solver_preference=solver, theta_anchor=None,
                theta_radius=theta_radius,
            )
            ev = self.module.evaluate_regression(data.X_train, data.y_train, data.X_test, data.y_test, beta, bias, data.y_scaler, delta=delta)
            return self._row(method, rho, data, beta, bias, obj, stats, C, ev)

        if method == "p2l_cvxpy":
            beta, bias, T, obj, stats = self.module.p2l_vanilla_cvxpy_score(
                data.X_train, data.y_train, rho=rho, delta=delta,
                tau_score=hp.get("tau_score", 1.0),
                score_mode=hp.get("score_mode", "abs_residual"),
                add_batch=hp.get("p2l_add_batch", 1024),
                max_add=hp.get("max_add", data.n_train),
                stop_quantile=hp.get("stop_quantile", 0.995),
                l2=l2, solver_preference=solver,
            )
            ev = self.module.evaluate_regression(data.X_train, data.y_train, data.X_test, data.y_test, beta, bias, data.y_scaler, delta=delta)
            return self._row(method, rho, data, beta, bias, obj, stats, T, ev)

        if method == "pafo":
            _validate_selected_prefix_preferent(hp)
            early_stop_every_default = None if self.key == "eps_regression" else 20
            early_stop_patience_default = 0 if self.key == "eps_regression" else 2
            tau_pafo = _derive_tau(hp, hp.get("tau_score", 1.0), task=self.key, delta=delta)
            beta, bias, T, obj, stats = self.module.p2l_gradient_trust_region_score(
                data.X_train, data.y_train, rho=rho, delta=delta,
                tau_score=tau_pafo,
                score_mode=hp.get("score_mode", "abs_residual"),
                stop_quantile=hp.get("stop_quantile", 0.995),
                max_add=hp.get("max_add", data.n_train),
                K_inner=hp.get("K_inner", 30),
                l2=l2,
                step_scale=hp.get("step_scale", 0.8),
                inner_batch_size=hp.get("inner_batch_size", 4096),
                final_polish_mode=hp.get("final_polish_mode", "rho_switch"),
                polish_switch_rho=hp.get("polish_switch_rho", 1e-2),
                final_polish_steps=hp.get("final_polish_steps", 1000),
                final_polish_batch=hp.get("final_polish_batch", 2048),
                final_polish_step_scale=hp.get("final_polish_step_scale", 0.05),
                final_adam_lr=hp.get("final_adam_lr", 0.005),
                final_adam_lr_decay=hp.get("final_adam_lr_decay", 0.0),
                final_lbfgs_maxiter=hp.get("final_lbfgs_maxiter", 50),
                final_lbfgs_ftol=hp.get("final_lbfgs_ftol", 1e-9),
                final_lbfgs_gtol=hp.get("final_lbfgs_gtol", 1e-6),
                final_polish_early_stop_every=hp.get("final_polish_early_stop_every", early_stop_every_default),
                final_polish_early_stop_patience=hp.get("final_polish_early_stop_patience", early_stop_patience_default),
                final_polish_early_stop_rel_tol=hp.get("final_polish_early_stop_rel_tol", 1e-4),
                background_size=hp.get("background_size", 0),
                background_batch=hp.get("background_batch", 0),
                mixed_polish_omega=hp.get("mixed_polish_omega", 1.0),
                use_background_set=hp.get("use_background_set", False),
                representative_batch_fraction=hp.get("representative_batch_fraction", 0.0),
                warm_start_mode=hp.get("warm_start_mode", "zero"),
                restore_prepolish_if_worse=hp.get("restore_prepolish_if_worse", False),
                prepolish_validation_size=hp.get("prepolish_validation_size", 0),
                prepolish_validation_metric=hp.get("prepolish_validation_metric", "rmse"),
                hybrid_validation_size=hp.get("hybrid_validation_size", 2048),
                hybrid_validation_metric=hp.get("hybrid_validation_metric", "huber" if self.key == "huber_regression" else "epsilon"),
                candidate_batch_sizes=tuple(hp.get("candidate_batch_sizes", ())),
                batch_cap_init=hp.get("batch_cap_init", 512),
                max_batch_absolute=hp.get("max_batch_absolute", 2048),
                max_batch_fraction_of_T=hp.get("max_batch_fraction_of_T", 1.0),
                bootstrap_outer_iters=hp.get("bootstrap_outer_iters", 1),
                bootstrap_batch=hp.get("bootstrap_batch", 512),
                bootstrap_min_T=hp.get("bootstrap_min_T", 512),
                monitor_top_q=hp.get("monitor_top_q", 0),
                trust_eta_low=hp.get("trust_eta_low", 0.25),
                trust_eta_high=hp.get("trust_eta_high", 0.75),
                trust_shrink=hp.get("trust_shrink", 0.5),
                trust_grow=hp.get("trust_grow", 1.5),
                alpha_low_rho=hp.get("alpha_low_rho", 0.10),
                alpha_mid_rho=hp.get("alpha_mid_rho", 0.15),
                alpha_high_rho=hp.get("alpha_high_rho", 0.25),
                rho_low_threshold=hp.get("rho_low_threshold", 1e-3),
                rho_mid_threshold=hp.get("rho_mid_threshold", 1e-2),
                pafo_perturbation_target=hp.get("pafo_perturbation_target", None),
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
                debug_print=hp.get("debug_print", False),
                **_residual_budget_kwargs(hp),
                **_correction_optimizer_kwargs(hp),
            )
            ev = self.module.evaluate_regression(data.X_train, data.y_train, data.X_test, data.y_test, beta, bias, data.y_scaler, delta=delta)
            return self._row(method, rho, data, beta, bias, obj, stats, T, ev)

        if _is_full_bundle_method(method):
            kind = "huber" if self.key == "huber_regression" else "epsilon"
            result = full_bundle.solve_regression_full_bundle(
                X=data.X_train,
                y=data.y_train,
                rho=float(rho),
                delta=float(delta),
                l2=float(l2),
                config=_full_bundle_config(hp),
                module=self.module,
                kind=kind,
            )
            beta = np.asarray(result.theta[:-1], dtype=np.float64)
            bias = float(result.theta[-1])
            ev = self.module.evaluate_regression(data.X_train, data.y_train, data.X_test, data.y_test, beta, bias, data.y_scaler, delta=delta)
            return self._row("full_bundle", rho, data, beta, bias, result.objective, result.stats, np.arange(data.n_train), ev)

        if _is_mro_method(method):
            k, k_ratio = _mro_k_from_config(data, hp)
            Z = mro.joint_xy_representation(data.X_train, data.y_train)
            cluster = self._cached_mro_cluster(data, Z, "joint_xy", k, hp, cfg)
            _, _, cert_fields = mro.maybe_compute_certificate(cfg, cluster, Z)
            Xbar = cluster.centers[:, :-1]
            ybar = cluster.centers[:, -1]
            if self.key == "eps_regression":
                beta, bias, clustered_obj, solve_time, used_solver, status = mro.solve_mro_epsilon_regression_cvxpy(
                    Xbar, ybar, cluster.weights, rho, delta, solver_preference=solver, ridge_gamma=l2,
                    theta_radius=theta_radius,
                )
            else:
                beta, bias, clustered_obj, solve_time, used_solver, status = mro.solve_mro_huber_regression_cvxpy(
                    Xbar, ybar, cluster.weights, rho, delta, solver_preference=solver, ridge_gamma=l2,
                    theta_radius=theta_radius,
                )
            stats = mro.MROStats()
            _finalize_mro_stats(stats, cluster, k_ratio, solve_time, used_solver, status, cert_fields)
            full_obj = self.module.robust_linreg_objective(data.X_train, data.y_train, beta, bias, rho, delta, l2=l2)
            ev = self.module.evaluate_regression(data.X_train, data.y_train, data.X_test, data.y_test, beta, bias, data.y_scaler, delta=delta)
            row = self._row(method, rho, data, beta, bias, full_obj, stats, np.arange(cluster.k), ev)
            row["mro_objective_clustered"] = float(clustered_obj)
            row["mro_objective_full_train"] = float(full_obj)
            _apply_mro_stats(row, stats)
            return row

        raise ValueError(f"Unknown method for {self.key}: {method}")


class EpsilonRegressionAdapter(RegressionAdapter):
    task_name = "regression"
    dualcore_kind = "dualcore_epsilon_paper"


class HuberRegressionAdapter(RegressionAdapter):
    task_name = "regression"
    dualcore_kind = "dualcore_huber_paper"


def get_model(model_key: str) -> BaseModelAdapter:
    return BaseModelAdapter.create(model_key)
