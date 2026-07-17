from __future__ import annotations

import math


def harmonic_sums(K: int) -> tuple[float, float]:
    K = int(K)
    S = sum(k ** -0.5 for k in range(1, K + 1))
    H = sum(1.0 / k for k in range(1, K + 1))
    return float(S), float(H)


def optimized_gamma(rho_w: float, L: float, K: int) -> float:
    _, H = harmonic_sums(K)
    return float(1.0 / (float(rho_w) * float(L) * math.sqrt(H)))


def generic_rate_bound(rho_w: float, L: float, K: int, gamma: float | None = None) -> tuple[float, float]:
    S, H = harmonic_sums(K)
    gamma_val = optimized_gamma(rho_w, L, K) if gamma is None else float(gamma)
    value = (2.0 / float(rho_w) ** 2 + 2.0 * gamma_val ** 2 * float(L) ** 2 * H) / (2.0 * gamma_val * S)
    return float(value), float(gamma_val)

