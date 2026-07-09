# MRO Implementation Notes

This project implements Mean Robust Optimization as a one-shot geometric compression baseline:

```text
KMeans clustering -> centroid weights -> weighted reduced DRO solve
```

The implementation intentionally does not use PAFO scoring, active-set selection, perturbation-aware batching, first-order selected-prefix updates, or P2L certificates for MRO.

Differences from the public MRO repository:

- The public repository does not implement these four supervised DRO objectives, so this project adds weighted CVXPy formulations for DRO-SVM, DRO-logistic, epsilon-insensitive DRO regression, and Huber DRO regression.
- Binary classification clusters signed features `y * x`, not `(x, y)`, to avoid fractional labels while preserving the margin representation.
- Regression clusters joint normalized attacked samples `(x, y)`, matching the solver representation.
- KMeans uses `random_state=seed` and `n_init=10` for reproducibility.
- `K >= N` bypasses KMeans and returns the exact empirical distribution.
- Runtime includes clustering time and weighted solve time.
- The main comparison uses the same `rho` grid as the other methods.
- Full attacked-train objective at the MRO solution is logged as a diagnostic.

The MRO-EK certificate code implements the EK-style base-radius template plus the MRO clustering correction. EK constants are not treated as hyperparameters. If theorem-valid constants are not supplied with provenance, certificate output is either rejected in strict mode or marked as diagnostic/invalid in non-strict mode.
