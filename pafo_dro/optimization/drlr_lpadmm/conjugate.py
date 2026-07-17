from __future__ import annotations

import numpy as np


def _xlogx(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    mask = x > 0.0
    out[mask] = x[mask] * np.log(x[mask])
    return out


def psi_conjugate(s: np.ndarray, b: float) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    b = float(b)
    out = np.full_like(s, np.inf, dtype=np.float64)
    finite = (s >= -1.0) & (s <= 1.0)
    if not np.any(finite):
        return out
    sf = s[finite]
    left_cut = 0.0 if b > 700.0 else -1.0 / (1.0 + np.exp(b))
    right_cut = 1.0 / (1.0 + np.exp(-b))
    vals = np.empty_like(sf)
    left = sf < left_cut
    mid = (sf >= left_cut) & (sf <= right_cut)
    right = sf > right_cut
    vals[left] = _xlogx(-sf[left]) + _xlogx(1.0 + sf[left])
    vals[mid] = sf[mid] * b - np.logaddexp(0.0, -b)
    vals[right] = _xlogx(1.0 - sf[right]) + _xlogx(sf[right]) + b
    out[finite] = vals
    return out
