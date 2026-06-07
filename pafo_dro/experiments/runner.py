from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from pafo_dro.methods import DEFAULT_METHODS
from pafo_dro.models import get_model


# Keep the CSV schema fixed so single runs, seed sweeps, and figure scripts can share outputs.
RESULT_COLUMNS = [
    "experiment", "dataset", "task", "model", "method", "rho", "seed",
    "objective", "train_objective", "weighted_objective",
    "time_total", "time_construct", "time_anchor", "time_layer", "time_solve",
    "time_coreset_construct", "time_coreset_anchor", "time_coreset_anchor_solve",
    "time_coreset_layer", "time_weighted_solve", "time_dualcore_overhead",
    "time_score", "time_select", "time_polish", "time_ray",
    "solver", "cvxpy_status",
    "N_train", "N_test", "d", "T_size", "T_ratio", "C_size", "C_ratio",
    "background_size", "background_overlap", "background_only_size",
    "effective_size", "effective_ratio", "outer_iters", "solve_calls",
    "avg_batch", "median_trust_ratio", "w_norm", "beta_norm", "lambda",
    "test_acc", "test_logloss", "test_err", "test_margin_lt1",
    "test_robust_branch_frac", "test_union", "train_union",
    "test_rmse", "test_rmse_orig", "test_mae", "test_mae_orig", "test_r2",
    "test_tube_violation_frac", "train_zero_slack_frac", "test_zero_slack_frac",
    "test_tail_frac",
]


def normalize_config(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(cfg)
    cfg.setdefault("experiment", {})
    cfg.setdefault("dataset", {})
    cfg.setdefault("model", {})
    cfg.setdefault("solver", {})
    cfg.setdefault("hyperparameters", {})
    cfg["experiment"].setdefault("seed", 0)
    cfg["experiment"].setdefault("name", cfg["model"].get("name", "pafo_dro"))
    cfg["experiment"].setdefault("output_dir", f"results/{cfg['experiment']['name']}")
    cfg["experiment"].setdefault("results_file", "results.csv")
    cfg["solver"].setdefault("preference", "MOSEK")
    cfg["methods"] = tuple(cfg.get("methods") or DEFAULT_METHODS)
    return cfg


def rho_values_from_config(cfg: dict[str, Any], override: list[float] | None = None) -> list[float]:
    if override:
        return [float(x) for x in override]
    model = cfg["model"]
    if "rho_values" in model:
        return [float(x) for x in model["rho_values"]]
    grid = model.get("rho_grid", {})
    if grid.get("type", "logspace") == "logspace":
        return [float(x) for x in np.logspace(grid.get("start", -4), grid.get("stop", -1), grid.get("num", 7))]
    raise ValueError(f"Unsupported rho grid: {grid}")


def _clean_row(row: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    out = {col: row.get(col, "") for col in RESULT_COLUMNS}
    out["experiment"] = cfg["experiment"]["name"]
    out["seed"] = int(cfg["experiment"].get("seed", 0))
    for key, value in list(out.items()):
        if isinstance(value, np.generic):
            out[key] = value.item()
        elif isinstance(value, float) and np.isnan(value):
            out[key] = ""
    return out


def write_results(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> Path:
    output_dir = Path(cfg["experiment"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / cfg["experiment"].get("results_file", "results.csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(_clean_row(row, cfg))
    meta_path = output_dir / "config_resolved.json"
    meta_path.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
    return path


def run_experiment(cfg: dict[str, Any], rho_override: list[float] | None = None) -> list[dict[str, Any]]:
    cfg = normalize_config(cfg)
    model_key = cfg["model"]["name"]
    model = get_model(model_key)
    data = model.load_dataset(cfg)
    rhos = rho_values_from_config(cfg, rho_override)

    rows: list[dict[str, Any]] = []
    print(f"Experiment: {cfg['experiment']['name']}")
    print(f"Dataset: {data.name} train={data.n_train} test={data.n_test} d={data.d}")
    print(f"Model: {model_key}; methods={', '.join(cfg['methods'])}; rho={rhos}")

    # Each rho-method pair is run independently; the config supplies attacks and hyperparameters.
    for rho in rhos:
        for method in cfg["methods"]:
            print(f"[{model_key}] rho={rho:.6g} method={method}")
            row = model.run_method(method, data, float(rho), cfg)
            rows.append(row)
            metric = row.get("test_acc", row.get("test_rmse_orig", ""))
            print(f"  objective={row.get('objective', ''):.6e} metric={metric} time={row.get('time_total', 0.0):.3f}s")

    path = write_results(rows, cfg)
    print(f"Wrote results: {path}")
    return rows
