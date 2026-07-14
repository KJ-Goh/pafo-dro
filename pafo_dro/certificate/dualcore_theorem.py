from __future__ import annotations

from .result_schema import CertificateResult, invalid_certificate


def unavailable_dualcore_certificate(*, task: str, event: str, reason: str) -> CertificateResult:
    return invalid_certificate(
        name="dualcore_certified",
        event=event,
        theorem_reference="Huang et al. NeurIPS 2022 Theorem 2",
        failure_reason=reason,
        assumptions={
            "certified_allocation_used": False,
            "positive_H_lower_available": False,
            "proof_constants_instantiated": False,
            "task": task,
        },
        constants={},
    )
