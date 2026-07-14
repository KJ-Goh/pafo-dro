from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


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
