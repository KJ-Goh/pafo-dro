from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .data_protocol import SupportManifest


class RegressionCertificateSpec(Protocol):
    name: str
    model_key: str

    def nominal_loss(self, beta: np.ndarray, bias: float, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        ...

    def pafo_score(self, beta: np.ndarray, bias: float, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        ...

    def loss_lipschitz_bound(self, beta: np.ndarray, support: SupportManifest) -> float:
        ...

    def uniform_loss_lipschitz_bound(self, parameter_radius: float, support: SupportManifest) -> float:
        ...

    def envelope_bound(self, support: SupportManifest) -> float:
        ...

    def score_lipschitz_bound(self, beta: np.ndarray, support: SupportManifest) -> float:
        ...

    def score_envelope_bound(self, support: SupportManifest) -> float:
        ...


@dataclass(frozen=True)
class EpsilonInsensitiveSpec:
    epsilon: float
    name: str = "superconductivity"
    model_key: str = "eps_regression"

    def nominal_loss(self, beta: np.ndarray, bias: float, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        residual = X @ np.asarray(beta, dtype=np.float64) + float(bias) - np.asarray(y, dtype=np.float64)
        return np.maximum(np.abs(residual) - float(self.epsilon), 0.0)

    def pafo_score(self, beta: np.ndarray, bias: float, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.nominal_loss(beta, bias, X, y)

    def loss_lipschitz_bound(self, beta: np.ndarray, support: SupportManifest) -> float:
        return float(np.sqrt(np.linalg.norm(beta) ** 2 + 1.0))

    def uniform_loss_lipschitz_bound(self, parameter_radius: float, support: SupportManifest) -> float:
        return float(np.sqrt(float(parameter_radius) ** 2 + 1.0))

    def envelope_bound(self, support: SupportManifest) -> float:
        if support.joint_radius is None:
            raise ValueError("Regression support manifest must include joint_radius.")
        return float(np.sqrt(float(support.feature_radius) ** 2 + 1.0))

    def score_lipschitz_bound(self, beta: np.ndarray, support: SupportManifest) -> float:
        return self.loss_lipschitz_bound(beta, support)

    def score_envelope_bound(self, support: SupportManifest) -> float:
        return self.envelope_bound(support)


@dataclass(frozen=True)
class HuberSpec:
    delta: float
    name: str = "appliances_energy"
    model_key: str = "huber_regression"

    def nominal_loss(self, beta: np.ndarray, bias: float, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        residual = X @ np.asarray(beta, dtype=np.float64) + float(bias) - np.asarray(y, dtype=np.float64)
        abs_r = np.abs(residual)
        d = float(self.delta)
        return np.where(abs_r <= d, 0.5 * abs_r * abs_r, d * abs_r - 0.5 * d * d)

    def pafo_score(self, beta: np.ndarray, bias: float, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.nominal_loss(beta, bias, X, y)

    def loss_lipschitz_bound(self, beta: np.ndarray, support: SupportManifest) -> float:
        return float(self.delta) * float(np.sqrt(np.linalg.norm(beta) ** 2 + 1.0))

    def uniform_loss_lipschitz_bound(self, parameter_radius: float, support: SupportManifest) -> float:
        return float(self.delta) * float(np.sqrt(float(parameter_radius) ** 2 + 1.0))

    def envelope_bound(self, support: SupportManifest) -> float:
        return float(self.delta) * float(np.sqrt(float(support.feature_radius) ** 2 + 1.0))

    def score_lipschitz_bound(self, beta: np.ndarray, support: SupportManifest) -> float:
        return self.loss_lipschitz_bound(beta, support)

    def score_envelope_bound(self, support: SupportManifest) -> float:
        return self.envelope_bound(support)


def spec_from_config(cfg: dict) -> RegressionCertificateSpec:
    model = cfg.get("model", {}) or {}
    key = str(model.get("name", ""))
    if key == "eps_regression":
        return EpsilonInsensitiveSpec(epsilon=float(model.get("epsilon", model.get("delta", 0.5))))
    if key == "huber_regression":
        return HuberSpec(delta=float(model.get("delta", 1.0)))
    raise ValueError(f"Certificate regression spec does not support model {key!r}.")
