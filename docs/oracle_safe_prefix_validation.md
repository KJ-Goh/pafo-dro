# Oracle Safe-Prefix Validation Notes

This note records the validation pass for the projected-optimizer oracle-residual safe-prefix PAFO controller.

## Controller Changes

- Certified PAFO now uses deterministic fixed-prefix initialization through `oracle_safe_prefix.initial_selected_size`.
- The certified controller separates selected-problem correction from growth certification:
  - correction target: `epsilon_k = correction_residual_fraction * G_loss`;
  - growth band: `Gamma_next = epsilon_k + H_k * target_growth_batch / (|T_k| + target_growth_batch)`;
  - certified cap: the selected-history safe-prefix formula.
- Strict violators remain `loss > tau`.
- The certified mode still admits a deterministic loss/index prefix and does not use realized shock to choose, shrink, or reject the batch.
- Final polishing and quantile stopping remain rejected in certified mode.

## Oracle Audit

- SVM and logistic use the SOC oracle residual with shared term `g_r = [0, ..., rho]`.
- Epsilon-insensitive regression and Huber regression use the unconstrained residual norm.
- The shock envelope uses the loss-only selected average `g_T`, excluding the shared term.
- Existing per-sample subgradient helpers are reused for selected averages and realized-shock diagnostics.

## Threshold Semantics

The primary configs now include `tau_policy`:

- SVM: `robust_slack`, preserving the robust slack tolerance.
- Logistic: `logistic_margin`, deriving `tau = log(1 + exp(-m_min))`.
- EPS: `max_absolute_residual`, deriving `tau = max(0, r_max - epsilon)`.
- Huber: `max_absolute_residual`, deriving `tau = h_delta(r_max)`.

These policies are semantic defaults, not test-set-selected values.

## Smoke Results

PAFO-only smoke runs at `rho = 0.001` were written under `results/oracle_safe_prefix_calibration/`.

| task | metric | active ratio | avg inner steps | termination |
| --- | ---: | ---: | ---: | --- |
| logistic LETTER | acc 0.9105 | 0.4567 | 8.4 | `p2l_stop_satisfied` |
| Huber Appliances | RMSE orig 99.8351 | 0.3880 | 1.8462 | `p2l_stop_satisfied` |
| EPS Superconductivity | RMSE orig 22.9113 | 0.5399 | 0.0769 | `p2l_stop_satisfied` |
| SVM MNIST | acc 0.9635 | 0.1754 | 0.8462 | `p2l_stop_satisfied` |

These runs address the initial failure modes:

- Logistic no longer terminates with `T_size = 0`.
- SVM no longer consumes the full dataset while taking zero correction steps.
- PAFO metrics are no longer constant at the initialization baseline.
- Regression runs now take correction steps when the configured correction target requires them.

## Full PAFO-Only Rho Sweep

PAFO-only 7-rho sweeps were written under `results/oracle_safe_prefix_calibration/full_pafo_*`.

| task | metric range | runtime range | active-ratio range | certified |
| --- | ---: | ---: | ---: | --- |
| logistic LETTER | acc 0.9105-0.9137 | 0.0043-0.0088s | 0.4415-0.5887 | yes |
| Huber Appliances | RMSE orig 99.6566-99.8379 | 0.1676-0.1834s | 0.3878-0.3933 | yes |
| EPS Superconductivity | RMSE orig 22.8656-22.9351 | 0.4579-0.5163s | 0.5389-0.5432 | yes |
| SVM MNIST | acc 0.9547-0.9690 | 0.3895-0.8180s | 0.1754-0.2459 | yes |

These are PAFO-only calibration checks, not final benchmark comparisons.

## Tests

The test suite includes helper tests and observed-failure regression tests:

- certified-cap algebra and maximality;
- SOC residual cases;
- unconstrained residual norm;
- nonempty logistic initialization when `tau > log(2)`;
- SVM correction under a tight correction target;
- regression correction under a tight correction target.

Command:

```bash
python3 -m unittest discover -s tests
```

Current result: 20 tests pass.

## Calibration Runner

Use:

```bash
python3 scripts/run_oracle_safe_prefix_calibration.py --rho 0.001
```

The runner writes exploratory PAFO calibration grids to `results/oracle_safe_prefix_calibration/` and records `calibration_runs.yaml`. It does not overwrite the main benchmark outputs.

## Remaining Limitations

- The smoke configurations are not a validation-selected final sweep.
- Full multi-rho calibration against baselines still needs to be run before claiming final benchmark superiority.
- The current projected first-order corrector is intentionally unchanged; the proximal optimizer is out of scope for this pass.
