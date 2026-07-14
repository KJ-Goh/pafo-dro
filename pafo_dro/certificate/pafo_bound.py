from __future__ import annotations

import functools
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp


def _log_choose(n: int | np.ndarray, k: int) -> np.ndarray:
    n_arr = np.asarray(n, dtype=np.float64)
    k_float = float(k)
    return np.where(
        n_arr >= k_float,
        gammaln(n_arr + 1.0) - gammaln(k_float + 1.0) - gammaln(n_arr - k_float + 1.0),
        -np.inf,
    )


def p2l_log_psi(epsilon: float, k: int, n: int, delta: float) -> float:
    k = int(k)
    n = int(n)
    delta = float(delta)
    epsilon = float(epsilon)
    if not (0 <= k <= n):
        raise ValueError("P2L selected size must satisfy 0 <= k <= n.")
    if n <= 0:
        raise ValueError("P2L sample size must be positive.")
    if not (0.0 < delta < 1.0):
        raise ValueError("P2L delta must lie in (0, 1).")
    if k >= n:
        return 0.0
    q = 1.0 - epsilon
    if not (0.0 < q <= 1.0):
        return math.inf
    log_q = math.log(q)
    log_c_n_k = float(_log_choose(n, k))
    m1 = np.arange(k, n, dtype=np.int64)
    terms_1 = math.log(delta / (2.0 * n)) + _log_choose(m1, k) - log_c_n_k - (n - m1).astype(np.float64) * log_q
    m2 = np.arange(n + 1, 4 * n + 1, dtype=np.int64)
    terms_2 = math.log(delta / (6.0 * n)) + _log_choose(m2, k) - log_c_n_k + (m2 - n).astype(np.float64) * log_q
    return float(logsumexp([logsumexp(terms_1), logsumexp(terms_2)]))


@functools.lru_cache(maxsize=1024)
def p2l_epsilon_bar(k: int, n: int, delta: float) -> float:
    k = int(k)
    n = int(n)
    delta = float(delta)
    if not (0 <= k <= n):
        raise ValueError("P2L selected size must satisfy 0 <= k <= n.")
    if n <= 0:
        raise ValueError("P2L sample size must be positive.")
    if k >= n:
        return 1.0
    lo = k / float(n)
    hi = np.nextafter(1.0, 0.0)
    f_lo = p2l_log_psi(lo, k, n, delta)
    f_hi = p2l_log_psi(hi, k, n, delta)
    if f_lo >= 0.0:
        return float(lo)
    if f_hi <= 0.0:
        return 1.0
    return float(brentq(lambda eps: p2l_log_psi(eps, k, n, delta), lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))
