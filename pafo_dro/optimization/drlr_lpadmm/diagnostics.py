from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DRLRFitResult:
    beta: np.ndarray
    lambda_opt: float
    radius: float
    kappa_label: float
    robust_objective_upper: float
    robust_objective_lower: float | None
    certified_full_gap: float | None
    runtime_training_s: float
    runtime_optimization_certificate_s: float
    total_runtime_s: float
    accuracy: float | None
    outer_evaluations: int
    inner_iterations: int
    beta_solves: int
    final_primal_residual: float
    final_dual_residual: float
    final_beta_kkt_residual: float
    paper_native_inner_theorem_valid: bool
    full_empirical_gap_certificate_valid: bool
    population_certificate_status: str
    objective_parity_with_pafo: bool
    valid: bool
    status: str
    failure_reason: str | None
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def accuracy(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    pred = np.sign(np.asarray(X, dtype=np.float64) @ np.asarray(beta, dtype=np.float64))
    pred[pred == 0] = 1.0
    return float(np.mean(pred == np.asarray(y, dtype=np.float64).reshape(-1)))

