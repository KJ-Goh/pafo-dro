# PAFO-DRO

Self-contained experiment project for the four validated PAFO-DRO comparisons used in the report.

The project evaluates the custom PAFO algorithm for distributionally robust optimization against:

- `full_cvxpy`
- `dualcore_cvxpy`
- `p2l_cvxpy`
- `pafo`

The current experiment suite contains exactly four tasks:

- MNIST 1-vs-7 DRO-SVM
- LETTER I-vs-J DRO-logistic regression
- Superconductivity epsilon-insensitive regression
- Appliances Energy Huber regression

Each experiment applies the configured training-set attack before fitting and evaluates predictive performance on the clean held-out test split. Classification reports clean test accuracy. Regression reports clean test RMSE on the original target scale.

## Layout

- `pafo_dro/` contains the importable experiment package.
- `pafo_dro/kernels/` contains the faithful numerical kernels for SVM, logistic, epsilon regression, and Huber regression.
- `pafo_dro/datasets/` loads local datasets and applies configured attacks.
- `pafo_dro/experiments/runner.py` orchestrates methods, rho sweeps, timing, and CSV output.
- `configs/` contains the four main experiment YAML configs plus `main_suite.yaml`.
- `scripts/` contains experiment, seed-sweep, timing, and figure-generation entry points.
- `data/` contains local datasets. The code does not download datasets.
- `results/` contains retained experiment CSVs and seed-sweep summaries.
- `Final_report/figures/experiments/` contains generated report figures.

## Data

The configs point directly to local files:

- `configs/svm_mnist.yaml`: `data/processed/mnist_1v7/mnist_1v7.npz`
- `configs/logistic_letter_ij.yaml`: `data/letter+recognition/letter-recognition.data`
- `configs/eps_superconductivity.yaml`: `data/superconductivty+data/train.csv`
- `configs/huber_appliances_energy.yaml`: `data/energydata_complete.csv`

Do not add downloader logic to the experiment code. If a dataset is missing, place it at the configured path or update the corresponding YAML `dataset.local_path`.

## Installation

From the project root:

```bash
python3 -m pip install -e .
```

The project depends on CVXPy and prefers MOSEK when available. The configs use `solver.strict: false`, so solver selection follows the runner's fallback behavior when the preferred solver is unavailable.

## Main Experiments

Run all four main experiments:

```bash
python3 scripts/run_experiment.py --config configs/main_suite.yaml
```

Run one experiment:

```bash
python3 scripts/run_experiment.py --config configs/svm_mnist.yaml
python3 scripts/run_experiment.py --config configs/logistic_letter_ij.yaml
python3 scripts/run_experiment.py --config configs/eps_superconductivity.yaml
python3 scripts/run_experiment.py --config configs/huber_appliances_energy.yaml
```

Run a smoke test with a smaller rho override:

```bash
python3 scripts/run_experiment.py --config configs/logistic_letter_ij.yaml --rho 1e-4
```

Main experiment outputs are written to:

- `results/svm_mnist_preferent/results.csv`
- `results/logistic_letter_ij_preferent_pafo/results.csv`
- `results/eps_superconductivity/results.csv`
- `results/huber_appliances_energy_preferent_pafo/results.csv`

Each output directory also stores `config_resolved.json`.

## Seed Sweeps

The seed sweep runs only `dualcore_cvxpy` and `pafo`. It shares each seed between the algorithm and the dataset attack, and uses the rho grid from each YAML config unless `--rho` is supplied for testing.

Run the default five-seed sweep for all four tasks:

```bash
python3 scripts/run_seed_sweep.py
```

Run one config:

```bash
python3 scripts/run_seed_sweep.py --config configs/logistic_letter_ij.yaml
```

Seed-sweep outputs are written to `results/seed_sweeps/`:

- `raw_results.csv`
- `summary_mean_std.csv`
- `paired_pafo_vs_dualcore.csv`
- `manifest.json`

## Figures

Generate the main single-seed experiment figures from the retained result CSVs:

```bash
python3 scripts/figures/make_experiments_chapter.py
```

This script now only produces graphs. It does not write the LaTeX chapter.

Generate the seed-sweep mean/std figures:

```bash
python3 scripts/figures/make_seed_sweep_figures.py
```

Generated figures are written under:

- `Final_report/figures/experiments/`
- `Final_report/figures/experiments/seed_sweeps/`

## Additional Utilities

Report phase timing for DUALCORE+CVXPy rows:

```bash
python3 scripts/report_dualcore_timing.py
```

Run the illustrative Huber tau/certificate sweep:

```bash
python3 scripts/run_huber_tau_certificate_sweep.py
```

Compute P2L-related bounds:

```bash
python3 scripts/p2l_bounds.py
```

## Configuration Notes

- Dataset choice, attack parameters, rho grids, methods, solver preference, and PAFO hyperparameters live in YAML configs.
- Editing a YAML config is enough before the next run; there is no separate build or regeneration step.
- The four main configs currently use preferent PAFO settings with zero warm start and top-prefix bootstrap selection where applicable.
- Regression PAFO polishing uses Adam for consistency.
- Perturbation and active-set behavior are implemented in the task kernels, not in the README.
