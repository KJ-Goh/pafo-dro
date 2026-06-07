from __future__ import annotations

import functools
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp


def _log_choose(n: int | np.ndarray, k: int) -> np.ndarray:
    """Return log binomial(n, k), vectorized over n."""
    n_arr = np.asarray(n, dtype=np.float64)
    k_float = float(k)

    out = (
        gammaln(n_arr + 1.0)
        - gammaln(k_float + 1.0)
        - gammaln(n_arr - k_float + 1.0)
    )
    return np.where(n_arr >= k_float, out, -np.inf)


def p2l_log_psi(epsilon: float, k: int, N: int, delta: float = 0.05) -> float:
    """Compute log Psi_{k,delta}(epsilon) in log-space."""
    k = int(k)
    N = int(N)
    delta = float(delta)
    epsilon = float(epsilon)

    if not (0 <= k <= N):
        raise ValueError(f"Expected 0 <= k <= N, got k={k}, N={N}")
    if N <= 0:
        raise ValueError(f"Expected N > 0, got {N}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"Expected delta in (0, 1), got {delta}")
    if k >= N:
        return 0.0

    q = 1.0 - epsilon
    if not (0.0 < q <= 1.0):
        return math.inf

    log_q = math.log(q)
    log_c_N_k = float(_log_choose(N, k))

    m1 = np.arange(k, N, dtype=np.int64)
    log_terms_1 = (
        math.log(delta / (2.0 * N))
        + _log_choose(m1, k)
        - log_c_N_k
        - (N - m1).astype(np.float64) * log_q
    )

    m2 = np.arange(N + 1, 4 * N + 1, dtype=np.int64)
    log_terms_2 = (
        math.log(delta / (6.0 * N))
        + _log_choose(m2, k)
        - log_c_N_k
        + (m2 - N).astype(np.float64) * log_q
    )

    return float(logsumexp([logsumexp(log_terms_1), logsumexp(log_terms_2)]))


@functools.lru_cache(maxsize=512)
def p2l_epsilon_bar(k: int, N: int, delta: float = 0.05) -> float:
    """Compute epsilon_bar(k, delta) for the P2L risk certificate."""
    k = int(k)
    N = int(N)
    delta = float(delta)

    if not (0 <= k <= N):
        raise ValueError(f"Expected 0 <= k <= N, got k={k}, N={N}")
    if N <= 0:
        raise ValueError(f"Expected N > 0, got {N}")
    if k >= N:
        return 1.0

    lo = k / float(N)
    hi = np.nextafter(1.0, 0.0)

    def f(eps: float) -> float:
        return p2l_log_psi(eps, k, N, delta)

    f_lo = f(lo)
    f_hi = f(hi)

    if f_lo >= 0.0:
        return float(lo)
    if f_hi <= 0.0:
        return 1.0

    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))


def add_p2l_bound_columns(df, delta: float = 0.05):
    """Add P2L bound columns to a DataFrame with T_size and N_train."""
    bounds = [
        p2l_epsilon_bar(k=int(row.T_size), N=int(row.N_train), delta=delta)
        for row in df.itertuples(index=False)
    ]
    out = df.copy()
    suffix = str(float(delta)).replace(".", "p")
    out[f"p2l_bound_delta_{suffix}"] = bounds
    return out


def _test_p2l_bound_basic() -> None:
    for N in [10, 25, 100]:
        prev = -1.0
        for k in range(0, N + 1):
            eps = p2l_epsilon_bar(k, N, delta=0.05)

            assert 0.0 <= eps <= 1.0
            assert eps + 1e-12 >= k / N
            assert eps + 1e-10 >= prev
            prev = eps

            if k < N:
                val = p2l_log_psi(eps, k, N, delta=0.05)
                assert abs(val) < 1e-6, (N, k, eps, val)
            else:
                assert eps == 1.0


if __name__ == "__main__":
    _test_p2l_bound_basic()
