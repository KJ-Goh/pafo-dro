from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CertificateResult:
    name: str
    valid: bool
    value: float | None
    confidence: float | None
    event: str
    theorem_reference: str
    constants: dict[str, float | int | str | bool | None]
    assumptions: dict[str, bool | str | float | int | None]
    warnings: list[str]
    failure_reason: str | None
    computation_time_s: float

    def to_dict(self, prefix: str | None = None) -> dict[str, Any]:
        data = asdict(self)
        if prefix is None:
            return data
        return {f"{prefix}_{key}": value for key, value in data.items()}


@dataclass(frozen=True)
class TheoremBoundResult:
    method: str
    task: str
    theorem_quantity: str
    subject_model: str
    status: str
    valid: bool
    value: float | None
    uncapped_value: float | None
    confidence_failure: float | None
    event: str
    radius: float | None
    residual: float | None
    constants: dict[str, float | int | str | bool | None]
    assumptions: dict[str, bool | float | str | int | None]
    solver: dict[str, float | str | bool | None]
    warnings: list[str]
    failure_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CertifiedModelResult:
    valid: bool
    method: str
    parameters: dict[str, np.ndarray | float] | None
    objective_reported: float | None
    objective_recomputed: float | None
    solver_status: str
    max_constraint_violation: float | None
    domain_feasible: bool
    failure_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.parameters is not None:
            data["parameters"] = {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in self.parameters.items()
            }
        return data


def bound_status(valid: bool, value: float | None, *, probability: bool = False) -> str:
    if not valid:
        return "not_instantiable"
    if probability and value is not None and float(value) >= 1.0:
        return "valid_vacuous"
    return "valid_nonvacuous"


def invalid_certificate(
    *,
    name: str,
    event: str,
    theorem_reference: str,
    failure_reason: str,
    assumptions: dict[str, bool | str | float | int | None] | None = None,
    constants: dict[str, float | int | str | bool | None] | None = None,
    warnings: list[str] | None = None,
    computation_time_s: float = 0.0,
) -> CertificateResult:
    return CertificateResult(
        name=name,
        valid=False,
        value=None,
        confidence=None,
        event=event,
        theorem_reference=theorem_reference,
        constants=dict(constants or {}),
        assumptions=dict(assumptions or {}),
        warnings=list(warnings or []),
        failure_reason=failure_reason,
        computation_time_s=float(computation_time_s),
    )
