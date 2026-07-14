from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .data_protocol import CertificateData, SupportManifest
from .parameter_domain import ParameterDomainManifest


@dataclass(frozen=True)
class CertificateTaskDefinition:
    task_name: str
    task_family: Literal["classification", "regression"]
    loss_name: str
    loss_parameters: dict[str, float]
    score_name: str
    wasserstein_order: Literal[1]
    ground_metric: str
    label_transport_cost: float | None
    parameter_domain: ParameterDomainManifest
    support_manifest: SupportManifest
    confidence_failure: float
    tau_cert: float
    gamma_ramp: float
    pilot_hash: str
    cert_indices_hash: str

    def to_json_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["parameter_domain"] = self.parameter_domain.to_json_dict()
        out["support_manifest"] = self.support_manifest.to_json_dict()
        return out

    def content_hash(self) -> str:
        payload = json.dumps(self.to_json_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_certificate_task_definition(
    *,
    data: CertificateData,
    model_key: str,
    loss_name: str,
    loss_parameters: dict[str, float],
    score_name: str,
    ground_metric: str,
    label_transport_cost: float | None,
    parameter_domain: ParameterDomainManifest,
    support_manifest: SupportManifest,
    confidence_failure: float,
    tau_cert: float,
    gamma_ramp: float,
) -> CertificateTaskDefinition:
    task_family: Literal["classification", "regression"]
    task_family = "classification" if model_key in {"svm", "logistic"} else "regression"
    return CertificateTaskDefinition(
        task_name=str(model_key),
        task_family=task_family,
        loss_name=str(loss_name),
        loss_parameters={str(k): float(v) for k, v in loss_parameters.items()},
        score_name=str(score_name),
        wasserstein_order=1,
        ground_metric=str(ground_metric),
        label_transport_cost=None if label_transport_cost is None else float(label_transport_cost),
        parameter_domain=parameter_domain,
        support_manifest=support_manifest,
        confidence_failure=float(confidence_failure),
        tau_cert=float(tau_cert),
        gamma_ramp=float(gamma_ramp),
        pilot_hash=data.provenance.pilot_indices_hash,
        cert_indices_hash=data.provenance.certificate_indices_hash,
    )
