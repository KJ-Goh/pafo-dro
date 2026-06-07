#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pafo_dro.experiments.runner import RESULT_COLUMNS, normalize_config, run_experiment


DEFAULT_CONFIGS = [
    "configs/svm_mnist.yaml",
    "configs/logistic_letter_ij.yaml",
    "configs/eps_superconductivity.yaml",
    "configs/huber_appliances_energy.yaml",
]
SEED_SWEEP_METHODS = ("dualcore_cvxpy", "pafo")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_config_paths(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        path = Path(raw)
        cfg = _load_yaml(path)
        if "experiments" in cfg:
            for child in cfg["experiments"]:
                child_path = Path(child)
                if not child_path.is_absolute():
                    child_path = path.parent.parent / child_path if str(child).startswith("configs/") else path.parent / child_path
                out.append(child_path)
        else:
            out.append(path)
    return out


def _seeded_config(base_cfg: dict[str, Any], seed: int, output_root: Path) -> dict[str, Any]:
    # The same seed drives the algorithm and the training-set attack for paired comparisons.
    cfg = deepcopy(base_cfg)
    cfg = normalize_config(cfg)
    base_name = str(cfg["experiment"]["name"])
    cfg["experiment"]["seed"] = int(seed)
    cfg["experiment"]["name"] = f"{base_name}_seed{seed}"
    cfg["experiment"]["output_dir"] = str(output_root / base_name / f"seed_{seed}")
    cfg["experiment"]["results_file"] = "results.csv"

    cfg["dataset"] = dict(cfg.get("dataset", {}))
    cfg["dataset"]["seed"] = int(seed)
    attack = dict(cfg["dataset"].get("attack", {}))
    if attack:
        attack["seed"] = int(seed)
        cfg["dataset"]["attack"] = attack

    cfg["methods"] = list(SEED_SWEEP_METHODS)
    return cfg


def _clean_rows(rows: list[dict[str, Any]], cfg: dict[str, Any], source_config: Path, sweep_name: str) -> list[dict[str, Any]]:
    cleaned = []
    for row in rows:
        out = {col: row.get(col, "") for col in RESULT_COLUMNS}
        out["experiment"] = cfg["experiment"]["name"]
        out["seed"] = int(cfg["experiment"]["seed"])
        out["source_config"] = str(source_config)
        out["sweep"] = sweep_name
        for key, value in list(out.items()):
            if isinstance(value, np.generic):
                out[key] = value.item()
            elif isinstance(value, float) and np.isnan(value):
                out[key] = ""
        cleaned.append(out)
    return cleaned


def _metric_column(task: str) -> tuple[str, str, bool]:
    if task == "classification":
        return "test_acc", "accuracy", True
    if task == "regression":
        return "test_rmse_orig", "rmse_orig", False
    raise ValueError(f"Unsupported task for seed sweep summary: {task}")


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    group_cols = ["source_config", "dataset", "task", "model", "method", "rho"]
    for keys, group in raw.groupby(group_cols, sort=True):
        source_config, dataset, task, model, method, rho = keys
        metric_col, metric_name, higher_is_better = _metric_column(str(task))
        metric = pd.to_numeric(group[metric_col], errors="coerce")
        runtime = pd.to_numeric(group["time_total"], errors="coerce")
        records.append({
            "source_config": source_config,
            "dataset": dataset,
            "task": task,
            "model": model,
            "method": method,
            "rho": float(rho),
            "metric_name": metric_name,
            "higher_is_better": bool(higher_is_better),
            "n_seeds": int(group["seed"].nunique()),
            "metric_mean": float(metric.mean()),
            "metric_std": float(metric.std(ddof=1)) if metric.count() > 1 else 0.0,
            "runtime_mean": float(runtime.mean()),
            "runtime_std": float(runtime.std(ddof=1)) if runtime.count() > 1 else 0.0,
        })
    return pd.DataFrame.from_records(records)


def _paired_summary(raw: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    group_cols = ["source_config", "dataset", "task", "model", "rho", "seed"]
    for keys, group in raw.groupby(group_cols, sort=True):
        source_config, dataset, task, model, rho, seed = keys
        if not {"dualcore_cvxpy", "pafo"}.issubset(set(group["method"])):
            continue
        dual = group[group["method"] == "dualcore_cvxpy"].iloc[0]
        pafo = group[group["method"] == "pafo"].iloc[0]
        metric_col, metric_name, higher_is_better = _metric_column(str(task))
        if higher_is_better:
            metric_delta = float(pafo[metric_col]) - float(dual[metric_col])
        else:
            metric_delta = float(dual[metric_col]) - float(pafo[metric_col])
        runtime_delta = float(dual["time_total"]) - float(pafo["time_total"])
        # Positive deltas mean PAFO is better for both predictive quality and runtime.
        records.append({
            "source_config": source_config,
            "dataset": dataset,
            "task": task,
            "model": model,
            "rho": float(rho),
            "seed": int(seed),
            "metric_name": metric_name,
            "metric_delta_pafo_minus_dualcore": metric_delta,
            "runtime_delta_dualcore_minus_pafo": runtime_delta,
            "pafo_metric_win": bool(metric_delta > 1e-12),
            "pafo_metric_tie": bool(abs(metric_delta) <= 1e-12),
            "pafo_runtime_win": bool(runtime_delta > 1e-12),
        })
    paired = pd.DataFrame.from_records(records)
    if paired.empty:
        return paired
    agg = paired.groupby(["source_config", "dataset", "task", "model", "rho", "metric_name"], sort=True).agg(
        n_seeds=("seed", "nunique"),
        metric_delta_mean=("metric_delta_pafo_minus_dualcore", "mean"),
        metric_delta_std=("metric_delta_pafo_minus_dualcore", "std"),
        runtime_delta_mean=("runtime_delta_dualcore_minus_pafo", "mean"),
        runtime_delta_std=("runtime_delta_dualcore_minus_pafo", "std"),
        pafo_metric_wins=("pafo_metric_win", "sum"),
        pafo_metric_ties=("pafo_metric_tie", "sum"),
        pafo_runtime_wins=("pafo_runtime_win", "sum"),
    ).reset_index()
    return agg.fillna({"metric_delta_std": 0.0, "runtime_delta_std": 0.0})


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run 5-seed reliability sweeps for PAFO vs DUALCORE+CVXPy. "
            "Both experiment seed and dataset attack seed are set to each seed."
        )
    )
    parser.add_argument("--config", action="append", help="Config YAML to run. Can be repeated. Defaults to the four main configs.")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4], help="Seeds shared by algorithm and attack.")
    parser.add_argument("--output-dir", default="results/seed_sweeps", help="Directory for raw and summary outputs.")
    parser.add_argument("--rho", nargs="*", type=float, help="Optional rho override for smoke/testing only.")
    args = parser.parse_args()

    config_paths = _load_config_paths(args.config or DEFAULT_CONFIGS)
    output_root = Path(args.output_dir)
    sweep_name = output_root.name
    all_rows: list[dict[str, Any]] = []

    for config_path in config_paths:
        base_cfg = _load_yaml(config_path)
        base_name = normalize_config(deepcopy(base_cfg))["experiment"]["name"]
        for seed in args.seeds:
            print(f"\n=== seed sweep: config={config_path} base={base_name} seed={seed} ===")
            cfg = _seeded_config(base_cfg, seed, output_root)
            rows = run_experiment(cfg, rho_override=args.rho)
            all_rows.extend(_clean_rows(rows, cfg, config_path, sweep_name))

    if not all_rows:
        raise RuntimeError("Seed sweep produced no rows.")

    raw_path = output_root / "raw_results.csv"
    raw_fieldnames = RESULT_COLUMNS + ["source_config", "sweep"]
    _write_csv(raw_path, all_rows, raw_fieldnames)

    raw_df = pd.DataFrame(all_rows)
    summary = _summarize(raw_df)
    paired = _paired_summary(raw_df)
    summary_path = output_root / "summary_mean_std.csv"
    paired_path = output_root / "paired_pafo_vs_dualcore.csv"
    summary.to_csv(summary_path, index=False)
    paired.to_csv(paired_path, index=False)

    manifest = {
        "configs": [str(p) for p in config_paths],
        "seeds": [int(s) for s in args.seeds],
        "methods": list(SEED_SWEEP_METHODS),
        "rho_override": args.rho,
        "raw_results": str(raw_path),
        "summary_mean_std": str(summary_path),
        "paired_pafo_vs_dualcore": str(paired_path),
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nWrote raw rows: {raw_path}")
    print(f"Wrote mean/std summary: {summary_path}")
    print(f"Wrote paired PAFO-vs-DUALCORE summary: {paired_path}")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
