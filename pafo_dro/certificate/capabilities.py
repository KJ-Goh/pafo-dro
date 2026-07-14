from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskCertificateCapability:
    model: str
    dualcore_theorem: str
    mro_theorem: str
    gao_theorem: str
    primary_tail_comparison: bool


CAPABILITIES: dict[str, TaskCertificateCapability] = {
    "svm": TaskCertificateCapability(
        model="svm",
        dualcore_theorem="supported_if_constants_certify",
        mro_theorem="unsupported_original_centroid_assumptions_discrete_labels",
        gao_theorem="unsupported_for_finite_label_cost_without_label_preserving_objective",
        primary_tail_comparison=False,
    ),
    "logistic": TaskCertificateCapability(
        model="logistic",
        dualcore_theorem="supported_if_constants_certify",
        mro_theorem="unsupported_original_centroid_assumptions_discrete_labels",
        gao_theorem="unsupported_for_finite_label_cost_without_label_preserving_objective",
        primary_tail_comparison=False,
    ),
    "eps_regression": TaskCertificateCapability(
        model="eps_regression",
        dualcore_theorem="empirical_only_until_envelope_specialization_is_reviewed",
        mro_theorem="supported_if_base_wasserstein_radius_backend_is_configured",
        gao_theorem="supported_bounded_support_corollary_2",
        primary_tail_comparison=True,
    ),
    "huber_regression": TaskCertificateCapability(
        model="huber_regression",
        dualcore_theorem="supported_if_constants_certify",
        mro_theorem="supported_radius_population_not_DK_value_theorem",
        gao_theorem="supported_bounded_support_corollary_2",
        primary_tail_comparison=True,
    ),
}


def capability_for_model(model: str) -> TaskCertificateCapability:
    try:
        return CAPABILITIES[str(model)]
    except KeyError as exc:
        raise ValueError(f"Unknown certificate capability for model {model!r}.") from exc
