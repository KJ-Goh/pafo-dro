from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from pafo_dro.methods.proximal_bundle import (
    CallbackBundleTask,
    ProximalBundleConfig,
    SelectedObjectiveEvaluation,
    solve_selected_with_proximal_bundle,
)


@dataclass
class FullBundleResult:
    theta: np.ndarray
    objective: float
    stats: Any
    correction_status: str


def _timed_stats(correction, total_time: float, selected_size: int, target: float) -> Any:
    timing = correction.timing or {}
    stats = SimpleNamespace()
    stats.total_time = float(total_time)
    stats.construct_time = 0.0
    stats.anchor_time = 0.0
    stats.anchor_solve_time = 0.0
    stats.layer_time = 0.0
    stats.solve_time = float(sum(timing.values()))
    stats.score_time = 0.0
    stats.select_time = 0.0
    stats.polish_time = 0.0
    stats.ray_time = 0.0
    stats.outer_iters = 1
    stats.solve_calls = 1
    stats.batch_sizes = [int(selected_size)]
    stats.trust_ratios = []
    stats.termination_reason = f"full_bundle_{correction.status}"
    stats.p2l_stop_satisfied = False
    stats.certified_run = False
    stats.correction_optimizer = "full_dataset_proximal_bundle"
    stats.proximal_eta = float("nan")
    stats.bundle_serious_steps = int(correction.serious_steps)
    stats.bundle_null_steps = int(correction.null_steps)
    stats.bundle_iterations = int(correction.bundle_iterations)
    stats.bundle_master_iterations = int(correction.total_master_iterations)
    stats.bundle_exact_selected_evaluations = int(correction.exact_selected_oracle_evaluations)
    stats.bundle_transport_cuts = 0
    stats.bundle_transport_evaluations = 0
    stats.bundle_master_failures = 1 if correction.status == "master_solve_failed" else 0
    stats.bundle_oracle_gate_stalls = 1 if correction.status == "oracle_gate_stalled" else 0
    stats.bundle_final_size = int(len(correction.bundle_state.cuts))
    stats.bundle_last_master_gap = float(correction.last_master_gap)
    stats.bundle_last_model_error = float(correction.last_model_error)
    stats.bundle_last_displacement_norm = float(correction.last_displacement_norm)
    stats.bundle_selected_eval_time = float(timing.get("selected_eval_time", 0.0))
    stats.bundle_master_time = float(timing.get("master_time", 0.0))
    stats.bundle_transport_time = float(timing.get("transport_time", 0.0))
    stats.bundle_projection_time = float(timing.get("projection_time", 0.0))
    stats.effective_size = int(selected_size)
    stats.effective_ratio = 1.0
    stats.full_bundle_status = str(correction.status)
    stats.full_bundle_target = float(target)
    stats.full_bundle_selected_size = int(selected_size)
    return stats


def _classification_full_bundle(
    *,
    X: np.ndarray,
    y: np.ndarray,
    rho: float,
    kappa: float,
    config: dict[str, Any],
    slack_fn,
    subgradient_fn,
    project_fn,
    objective_fn,
) -> FullBundleResult:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = X.shape
    idx = np.arange(n, dtype=int)
    bundle_config = ProximalBundleConfig.from_dict(config)
    target_fraction = float(config.get("target_fraction", config.get("correction_residual_fraction", 1e-3)))
    target_abs = config.get("target_abs")
    R_x = float(np.max(np.linalg.norm(X, axis=1))) if X.size else 1.0
    G_l = float(np.sqrt(R_x * R_x + float(kappa) ** 2))
    target = float(target_abs) if target_abs not in (None, "") else float(target_fraction) * G_l

    def mean_loss_components(theta_eval: np.ndarray, selected: np.ndarray) -> tuple[float, np.ndarray]:
        theta_eval = project_fn(theta_eval, d)
        w_eval = theta_eval[:d]
        lam_eval = float(theta_eval[d])
        losses = slack_fn(X[selected], y[selected], w_eval, lam_eval, kappa)
        grads = subgradient_fn(X[selected], y[selected], w_eval, lam_eval, kappa)
        return float(np.mean(losses)), np.mean(grads, axis=0)

    def selected_objective(theta_eval: np.ndarray, selected: np.ndarray) -> SelectedObjectiveEvaluation:
        theta_eval = project_fn(theta_eval, d)
        mean_loss, mean_grad = mean_loss_components(theta_eval, selected)
        reg_grad = np.zeros(d + 1, dtype=np.float64)
        reg_grad[-1] = float(rho)
        reg_value = float(rho * float(theta_eval[d]))
        return SelectedObjectiveEvaluation(
            theta=theta_eval,
            objective_value=float(reg_value + mean_loss),
            full_subgradient=reg_grad + mean_grad,
            regularizer_value=reg_value,
            regularizer_subgradient=reg_grad,
            mean_selected_loss=mean_loss,
            mean_selected_loss_subgradient=mean_grad,
        )

    def residual(theta_eval: np.ndarray, selected: np.ndarray) -> float:
        theta_eval = project_fn(theta_eval, d)
        _, mean_grad = mean_loss_components(theta_eval, selected)
        reg_grad = np.zeros(d + 1, dtype=np.float64)
        reg_grad[-1] = float(rho)
        projected = project_fn(theta_eval - (reg_grad + mean_grad), d)
        return float(np.linalg.norm(theta_eval - projected))

    task = CallbackBundleTask(
        dimension=d + 1,
        evaluate_selected_objective_fn=selected_objective,
        evaluate_mean_loss_components_fn=mean_loss_components,
        project_fn=lambda z: project_fn(z, d),
        oracle_residual_fn=residual,
    )
    theta0 = project_fn(np.concatenate([np.zeros(d, dtype=np.float64), np.array([1.0])]), d)
    start = time.perf_counter()
    correction = solve_selected_with_proximal_bundle(task, idx, theta0, None, target, bundle_config)
    total = time.perf_counter() - start
    theta = project_fn(correction.theta, d)
    return FullBundleResult(
        theta=theta,
        objective=float(objective_fn(X, y, theta[:d], float(theta[d]), kappa, rho)),
        stats=_timed_stats(correction, total, n, target),
        correction_status=correction.status,
    )


def solve_svm_full_bundle(X, y, rho: float, kappa: float, config: dict[str, Any], svm_module) -> FullBundleResult:
    return _classification_full_bundle(
        X=X,
        y=y,
        rho=rho,
        kappa=kappa,
        config=config,
        slack_fn=svm_module.dro_slack_all_with_robust,
        subgradient_fn=svm_module.dro_per_sample_loss_subgradients,
        project_fn=svm_module.svm_project_theta,
        objective_fn=svm_module.dro_objective_value,
    )


def solve_logistic_full_bundle(X, y, rho: float, kappa: float, config: dict[str, Any], logistic_module) -> FullBundleResult:
    return _classification_full_bundle(
        X=X,
        y=y,
        rho=rho,
        kappa=kappa,
        config=config,
        slack_fn=logistic_module.logistic_dro_slack_all,
        subgradient_fn=logistic_module.logistic_per_sample_loss_subgradients,
        project_fn=logistic_module.logistic_project_theta,
        objective_fn=logistic_module.logistic_dro_objective,
    )


def solve_regression_full_bundle(
    *,
    X: np.ndarray,
    y: np.ndarray,
    rho: float,
    delta: float,
    l2: float,
    config: dict[str, Any],
    module,
    kind: str,
) -> FullBundleResult:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = X.shape
    idx = np.arange(n, dtype=int)
    bundle_config = ProximalBundleConfig.from_dict(config)
    target_fraction = float(config.get("target_fraction", config.get("correction_residual_fraction", 1e-3)))
    target_abs = config.get("target_abs")
    scale = float(delta) if kind == "huber" else 1.0
    R_aug = float(np.max(np.sqrt(np.sum(X * X, axis=1) + 1.0))) if X.size else np.sqrt(2.0)
    target = float(target_abs) if target_abs not in (None, "") else target_fraction * scale * R_aug

    loss_fn = module.per_sample_huber_losses if kind == "huber" else module.per_sample_epsilon_losses
    grad_fn = module.per_sample_huber_subgradients if kind == "huber" else module.per_sample_epsilon_subgradients

    def pack(beta: np.ndarray, bias: float) -> np.ndarray:
        return np.concatenate([np.asarray(beta, dtype=np.float64).reshape(-1), np.array([float(bias)])])

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, float]:
        theta = np.asarray(theta, dtype=np.float64).reshape(-1)
        return theta[:d], float(theta[d])

    def regularizer(theta_eval: np.ndarray) -> tuple[float, np.ndarray]:
        beta_eval, _ = unpack(theta_eval)
        radius = np.sqrt(float(np.dot(beta_eval, beta_eval)) + 1.0)
        value = float(rho) * scale * radius + 0.5 * float(l2) * float(np.dot(beta_eval, beta_eval))
        grad_beta = float(rho) * scale * beta_eval / radius
        if l2 > 0:
            grad_beta = grad_beta + float(l2) * beta_eval
        return value, pack(grad_beta, 0.0)

    def mean_loss_components(theta_eval: np.ndarray, selected: np.ndarray) -> tuple[float, np.ndarray]:
        beta_eval, bias_eval = unpack(theta_eval)
        losses = loss_fn(X[selected], y[selected], beta_eval, bias_eval, delta)
        grads = grad_fn(X[selected], y[selected], beta_eval, bias_eval, delta)
        return float(np.mean(losses)), np.mean(grads, axis=0)

    def selected_objective(theta_eval: np.ndarray, selected: np.ndarray) -> SelectedObjectiveEvaluation:
        theta_eval = np.asarray(theta_eval, dtype=np.float64).reshape(-1)
        reg_value, reg_grad = regularizer(theta_eval)
        mean_loss, mean_grad = mean_loss_components(theta_eval, selected)
        return SelectedObjectiveEvaluation(
            theta=theta_eval,
            objective_value=float(reg_value + mean_loss),
            full_subgradient=reg_grad + mean_grad,
            regularizer_value=reg_value,
            regularizer_subgradient=reg_grad,
            mean_selected_loss=mean_loss,
            mean_selected_loss_subgradient=mean_grad,
        )

    def residual(theta_eval: np.ndarray, selected: np.ndarray) -> float:
        _, reg_grad = regularizer(theta_eval)
        _, mean_grad = mean_loss_components(theta_eval, selected)
        return float(np.linalg.norm(reg_grad + mean_grad))

    task = CallbackBundleTask(
        dimension=d + 1,
        evaluate_selected_objective_fn=selected_objective,
        evaluate_mean_loss_components_fn=mean_loss_components,
        project_fn=lambda z: np.asarray(z, dtype=np.float64).reshape(-1),
        oracle_residual_fn=residual,
    )
    theta0 = np.zeros(d + 1, dtype=np.float64)
    start = time.perf_counter()
    correction = solve_selected_with_proximal_bundle(task, idx, theta0, None, target, bundle_config)
    total = time.perf_counter() - start
    theta = np.asarray(correction.theta, dtype=np.float64).reshape(-1)
    beta, bias = unpack(theta)
    return FullBundleResult(
        theta=theta,
        objective=float(module.robust_linreg_objective(X, y, beta, bias, rho, delta, l2=l2)),
        stats=_timed_stats(correction, total, n, target),
        correction_status=correction.status,
    )
