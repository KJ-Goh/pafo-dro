from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EpiDRSVMFitResult:
    w: np.ndarray
    lam: float
    rho_w: float
    kappa_label: float
    method: str
    runtime_training_s: float
    runtime_optimization_certificate_s: float
    total_runtime_s: float
    accuracy: float | None
    robust_objective_upper: float
    dual_lower_bound_cheap: float | None
    dual_lower_bound_tight: float | None
    empirical_gap_bound: float | None
    generic_rate_bound: float | None
    best_epoch: int
    epochs_completed: int
    sample_updates: int
    full_objective_evaluations: int
    soc_projections: int
    proximal_updates: int
    maximum_prox_kkt_residual: float | None
    maximum_feasibility_residual: float
    subgradient_bound_L: float | None
    paper_generic_rate_valid: bool
    paper_linear_rate_valid: bool
    a_posteriori_empirical_gap_valid: bool
    gao_population_certificate_valid: bool
    objective_parity_with_pafo: bool
    valid: bool
    status: str
    failure_reason: str | None
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def accuracy(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    pred = np.sign(np.asarray(X, dtype=np.float64) @ np.asarray(w, dtype=np.float64))
    pred[pred == 0] = 1.0
    return float(np.mean(pred == np.asarray(y, dtype=np.float64).reshape(-1)))

