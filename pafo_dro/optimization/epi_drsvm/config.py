from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EpiDRSVMEmpiricalConfig:
    method: Literal["isg", "ippa", "hybrid"] = "ippa"
    initial_step: float = 0.05
    step_decay: float = 0.98
    max_epochs: int = 8
    min_step: float = 1.0e-5
    batch_size: int = 1
    fixed_order_seed: int = 15
    tie_tolerance: float = 1.0e-10
    objective_check_every: int = 1
    relative_objective_tolerance: float = 1.0e-6
    stationarity_tolerance: float = 1.0e-5
    prox_primal_tolerance: float = 1.0e-6
    prox_kkt_tolerance: float = 1.0e-5
    root_tolerance: float = 1.0e-8
    warm_start_radius_grid: bool = False
    hybrid_isg_epochs: int | None = None
    hybrid_switch_residual: float | None = None
    initial_lambda: float = 1.0
    max_prox_dual_iterations: int = 12

    @classmethod
    def from_dict(cls, data: dict | None) -> "EpiDRSVMEmpiricalConfig":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(data or {}).items() if k in allowed})


@dataclass(frozen=True)
class EpiDRSVMTheoremConfig:
    method: Literal["isg", "ippa"] = "isg"
    epoch_budget: int = 6
    gamma: float | None = None
    optimize_gamma_from_bound: bool = True
    fixed_order_seed: int = 15
    tie_tolerance: float = 1.0e-10
    prox_primal_tolerance: float = 1.0e-6
    prox_kkt_tolerance: float = 1.0e-5
    compute_cheap_dual: bool = True
    compute_tight_dual: bool = False
    dual_solver: str = "CLARABEL"
    dual_feasibility_tolerance: float = 1.0e-8

    @classmethod
    def from_dict(cls, data: dict | None) -> "EpiDRSVMTheoremConfig":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(data or {}).items() if k in allowed})

