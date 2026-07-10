#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import itertools
from pathlib import Path
from typing import Any

import yaml

from pafo_dro.experiments import run_experiment


DEFAULT_CONFIGS = [
    "configs/svm_mnist.yaml",
    "configs/logistic_letter_ij.yaml",
    "configs/eps_superconductivity.yaml",
    "configs/huber_appliances_energy.yaml",
]


def _as_list(value: Any, default: list[Any]) -> list[Any]:
    if value is None:
        return list(default)
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _set_oracle_policy(cfg: dict[str, Any], correction_fraction: float, target_growth: int) -> None:
    hp = cfg.setdefault("hyperparameters", {})
    oracle = dict(hp.get("oracle_safe_prefix", {}) or {})
    oracle["residual_policy"] = "correction_target_plus_growth"
    oracle["correction_residual_fraction"] = float(correction_fraction)
    oracle["target_growth_batch"] = int(target_growth)
    oracle.setdefault("initial_selection_strategy", "fixed_prefix")
    oracle.setdefault("residual_schedule", "constant")
    hp["oracle_safe_prefix"] = oracle
    hp["pafo_batching"] = "oracle_residual_budget_safe_prefix"


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PAFO oracle-safe-prefix calibration grids without overwriting main results.")
    parser.add_argument("--configs", nargs="*", default=DEFAULT_CONFIGS)
    parser.add_argument("--rho", nargs="*", type=float, default=[0.001])
    parser.add_argument("--correction-grid", nargs="*", type=float, default=[1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 5.0e-2])
    parser.add_argument("--growth-grid", nargs="*", type=int, default=[32, 128, 512])
    parser.add_argument("--output-root", default="results/oracle_safe_prefix_calibration")
    parser.add_argument("--all-methods", action="store_true", help="Run configured baselines too; default runs PAFO only.")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    records: list[dict[str, Any]] = []
    for config_name in args.configs:
        base_path = Path(config_name)
        base_cfg = _load_config(base_path)
        exp_name = base_cfg["experiment"]["name"]
        for correction, growth in itertools.product(args.correction_grid, args.growth_grid):
            cfg = copy.deepcopy(base_cfg)
            _set_oracle_policy(cfg, correction, growth)
            if not args.all_methods:
                cfg["methods"] = ["pafo"]
            run_name = f"{exp_name}_corr{correction:g}_growth{growth}"
            cfg["experiment"]["output_dir"] = str(output_root / run_name)
            cfg["experiment"]["results_file"] = "results.csv"
            cfg["experiment"]["calibration_protocol"] = "exploratory_grid_no_test_selection"
            print(f"RUN {run_name}")
            run_experiment(cfg, rho_override=args.rho)
            records.append({
                "config": str(base_path),
                "experiment": exp_name,
                "correction_residual_fraction": float(correction),
                "target_growth_batch": int(growth),
                "output_dir": cfg["experiment"]["output_dir"],
                "rho": list(args.rho),
                "methods": list(cfg.get("methods", [])),
                "protocol": cfg["experiment"]["calibration_protocol"],
            })

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "calibration_runs.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump({"runs": records}, f, sort_keys=False)


if __name__ == "__main__":
    main()
