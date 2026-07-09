#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pafo_dro.experiments.runner import RESULT_COLUMNS, normalize_config, run_experiment


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ratio_tag(ratio: float) -> str:
    return f"{float(ratio):.6g}".replace(".", "p").replace("-", "m")


def _mro_ratios(cfg: dict[str, Any]) -> list[float]:
    hp = cfg.get("hyperparameters", {}) or {}
    mro_cfg = hp.get("mro", {}) or {}
    ratios = [float(x) for x in mro_cfg.get("k_ratios", [mro_cfg.get("selected_main_ratio", 0.15)])]
    if bool(mro_cfg.get("include_k_full_sanity", False)) and 1.0 not in ratios:
        ratios.append(1.0)
    seen = set()
    out = []
    for ratio in ratios:
        key = round(float(ratio), 12)
        if key not in seen:
            seen.add(key)
            out.append(float(ratio))
    return out


def run_mro_sweep(config_path: Path, rho: list[float] | None, output_root: Path | None) -> Path:
    base = normalize_config(_load_yaml(config_path))
    base_output = output_root or Path(base["experiment"]["output_dir"]) / "mro_sweep"
    base_output.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    for ratio in _mro_ratios(base):
        cfg = copy.deepcopy(base)
        cfg["methods"] = ["MRO-CVX-same-rho"]
        cfg["hyperparameters"].setdefault("mro", {})
        cfg["hyperparameters"]["mro"]["selected_main_ratio"] = float(ratio)
        cfg["experiment"]["name"] = f"{base['experiment']['name']}_mro_k{_ratio_tag(ratio)}"
        cfg["experiment"]["output_dir"] = str(base_output / f"k_ratio_{_ratio_tag(ratio)}")
        rows = run_experiment(cfg, rho_override=rho)
        for row in rows:
            row["experiment"] = cfg["experiment"]["name"]
            row["seed"] = int(cfg["experiment"].get("seed", 0))
        all_rows.extend(rows)

    summary_path = base_output / "summary_by_rho_k.csv"
    columns = list(RESULT_COLUMNS)
    extra = sorted({key for row in all_rows for key in row if key not in columns and not key.startswith("_")})
    columns.extend(extra)
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MRO-CVX same-rho K-ratio sweep for a PAFO-DRO config.")
    parser.add_argument("--config", required=True, help="Experiment YAML config.")
    parser.add_argument("--rho", nargs="*", type=float, help="Optional rho override for smoke runs.")
    parser.add_argument("--output-root", type=Path, help="Optional output directory for the sweep.")
    args = parser.parse_args()
    path = run_mro_sweep(Path(args.config), args.rho, args.output_root)
    print(f"Wrote MRO sweep summary: {path}")


if __name__ == "__main__":
    main()
