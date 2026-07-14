from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class ParameterDomainManifest:
    parameter_dimension: int
    center: list[float]
    radius: float
    lambda_cap: float | None
    chosen_from: Literal["a_priori", "pilot"]
    boundary_hit: bool
    theta_norm: float | None
    tolerance: float

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def parameter_domain_manifest(
    *,
    parameter_dimension: int,
    parameter_radius: float,
    lambda_cap: float | None,
    theta: np.ndarray | None,
    chosen_from: Literal["a_priori", "pilot"] = "a_priori",
    tolerance: float = 1e-8,
) -> ParameterDomainManifest:
    theta_norm: float | None
    boundary_hit = False
    if theta is None:
        theta_norm = None
    else:
        theta_norm = float(np.linalg.norm(np.asarray(theta, dtype=np.float64).reshape(-1)))
        boundary_hit = bool(theta_norm >= float(parameter_radius) - float(tolerance))
    return ParameterDomainManifest(
        parameter_dimension=int(parameter_dimension),
        center=[0.0] * int(parameter_dimension),
        radius=float(parameter_radius),
        lambda_cap=None if lambda_cap is None else float(lambda_cap),
        chosen_from=chosen_from,
        boundary_hit=boundary_hit,
        theta_norm=theta_norm,
        tolerance=float(tolerance),
    )
