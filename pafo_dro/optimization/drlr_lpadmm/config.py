from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class DRLREmpiricalConfig:
    initial_admm_penalty: float = 1.0e-3
    penalty_growth: float = 1.04
    max_inner_iterations: int = 500
    tol_primal: float = 1.0e-5
    tol_dual: float = 1.0e-5
    tol_objective: float = 1.0e-7
    tol_beta_kkt: float = 1.0e-6
    outer_method: Literal["golden", "brent"] = "golden"
    outer_lambda_tolerance: float = 1.0e-3
    outer_max_evaluations: int = 28
    beta_solver: Literal["dense_cholesky", "sparse_factorization", "matrix_free_cg"] = "dense_cholesky"
    warm_start_outer: bool = True
    warm_start_radius_grid: bool = False
    final_max_inner_iterations: int = 1000
    final_tol_primal: float = 5.0e-6
    final_tol_dual: float = 5.0e-6
    seed: int = 0

    @classmethod
    def from_dict(cls, data: dict | None) -> "DRLREmpiricalConfig":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(data or {}).items() if k in allowed})


@dataclass(frozen=True)
class DRLRTheoremConfig:
    admm_penalty: float | None = None
    admm_penalty_scale: float = 4.0
    max_inner_iterations: int = 1200
    tol_primal: float = 2.0e-5
    tol_dual: float = 2.0e-5
    tol_objective: float = 1.0e-8
    tol_beta_kkt: float = 1.0e-6
    tol_mu_prox: float = 1.0e-6
    target_inner_gap: float = 5.0e-4
    target_full_gap: float = 5.0e-3
    max_outer_intervals: int = 32
    beta_solver: str = "dense_cholesky"
    use_paper_native_average: bool = True
    seed: int = 0

    @classmethod
    def from_dict(cls, data: dict | None) -> "DRLRTheoremConfig":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(data or {}).items() if k in allowed})

