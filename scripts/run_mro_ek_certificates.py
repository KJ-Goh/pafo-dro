#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pafo_dro.experiments.runner import normalize_config, run_experiment


SUMMARY_COLUMNS = [
    "task", "dataset", "model", "seed", "rho", "N", "m", "K", "K_over_N",
    "beta", "p", "epsilon_base_ek", "eta_root", "epsilon_mro_cert",
    "rho_mro_cert", "certificate_status", "test_accuracy", "test_rmse",
    "runtime_cluster_sec", "runtime_cert_radius_sec", "runtime_cert_train_sec",
    "posthoc_bound_value", "certified_train_bound_value", "certified_train_rho",
    "certified_train_test_accuracy", "certified_train_test_rmse",
    "same_rho_train_objective",
]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ratios(cfg: dict[str, Any]) -> list[float]:
    mro_cfg = ((cfg.get("hyperparameters", {}) or {}).get("mro", {}) or {})
    ratios = [float(x) for x in mro_cfg.get("k_ratios", [mro_cfg.get("selected_main_ratio", 0.15)])]
    if bool(mro_cfg.get("include_k_full_sanity", False)) and 1.0 not in ratios:
        ratios.append(1.0)
    return ratios


def _tag(value: float) -> str:
    return f"{float(value):.6g}".replace(".", "p").replace("-", "m")


def _certificate_row(row: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    cert = cfg.get("certificate", {}) or {}
    return {
        "task": row.get("task", ""),
        "dataset": row.get("dataset", ""),
        "model": row.get("model", ""),
        "seed": cfg["experiment"].get("seed", 0),
        "rho": row.get("rho", ""),
        "N": row.get("N_train", ""),
        "m": row.get("d", ""),
        "K": row.get("mro_k", ""),
        "K_over_N": row.get("mro_k_ratio", ""),
        "beta": cert.get("beta", ""),
        "p": cert.get("p", ""),
        "epsilon_base_ek": row.get("mro_epsilon_base_ek", ""),
        "eta_root": row.get("mro_eta_root", ""),
        "epsilon_mro_cert": row.get("mro_epsilon_cert", ""),
        "rho_mro_cert": row.get("mro_rho_cert", ""),
        "certificate_status": row.get("mro_certificate_status", ""),
        "test_accuracy": row.get("test_acc", ""),
        "test_rmse": row.get("test_rmse_orig", ""),
        "runtime_cluster_sec": row.get("mro_cluster_time", ""),
        "runtime_cert_radius_sec": 0.0,
        "runtime_cert_train_sec": "",
        "posthoc_bound_value": "",
        "certified_train_bound_value": "",
        "certified_train_rho": "",
        "certified_train_test_accuracy": "",
        "certified_train_test_rmse": "",
        "same_rho_train_objective": row.get("mro_objective_full_train", ""),
    }


def run_certificates(
    config_path: Path,
    certificate_path: Path,
    rho: list[float] | None,
    output_root: Path,
    allow_diagnostic: bool,
) -> tuple[Path, Path]:
    base = normalize_config(_load_yaml(config_path))
    cert_doc = _load_yaml(certificate_path)
    cert_cfg = copy.deepcopy(cert_doc.get("certificate", cert_doc))
    if allow_diagnostic:
        cert_cfg["strict_theorem_mode"] = False
        cert_cfg["fail_if_constants_missing"] = False

    raw_dir = output_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for ratio in _ratios(base):
        cfg = copy.deepcopy(base)
        cfg["certificate"] = copy.deepcopy(cert_cfg)
        cfg["methods"] = ["MRO-CVX-same-rho"]
        cfg["hyperparameters"].setdefault("mro", {})
        cfg["hyperparameters"]["mro"]["selected_main_ratio"] = float(ratio)
        cfg["experiment"]["name"] = f"{base['experiment']['name']}_mro_ek_k{_tag(ratio)}"
        cfg["experiment"]["output_dir"] = str(output_root / f"k_ratio_{_tag(ratio)}")
        rows = run_experiment(cfg, rho_override=rho)
        ratio_summary_rows = [_certificate_row(row, cfg) for row in rows]

        train_at_certified = bool((cert_cfg.get("outputs", {}) or {}).get("train_at_certified_radius", False))
        finite_cert_rhos = [
            float(row["mro_rho_cert"])
            for row in rows
            if row.get("mro_rho_cert") not in ("", None) and math.isfinite(float(row["mro_rho_cert"]))
        ]
        if train_at_certified and finite_cert_rhos:
            rho_cert = finite_cert_rhos[0]
            cfg_cert = copy.deepcopy(cfg)
            cfg_cert["experiment"]["name"] = f"{cfg['experiment']['name']}_certified_radius"
            cfg_cert["experiment"]["output_dir"] = str(output_root / f"k_ratio_{_tag(ratio)}_certified_radius")
            cert_rows = run_experiment(cfg_cert, rho_override=[rho_cert])
            cert_row = cert_rows[0]
            for out_row in ratio_summary_rows:
                out_row["runtime_cert_train_sec"] = cert_row.get("time_total", "")
                out_row["certified_train_bound_value"] = cert_row.get("mro_objective_full_train", "")
                out_row["certified_train_rho"] = rho_cert
                out_row["certified_train_test_accuracy"] = cert_row.get("test_acc", "")
                out_row["certified_train_test_rmse"] = cert_row.get("test_rmse_orig", "")
        summary_rows.extend(ratio_summary_rows)

    raw_path = raw_dir / f"{base['experiment']['name']}.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for row in summary_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    summary_path = output_root / "summary_by_task_rho_k.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)
    return raw_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute MRO-EK certificate records for an experiment config.")
    parser.add_argument("--config", required=True, help="Experiment YAML config.")
    parser.add_argument("--certificate-config", default="configs/mro_ek_certificate.yaml")
    parser.add_argument("--rho", nargs="*", type=float, help="Optional rho override.")
    parser.add_argument("--output-root", type=Path, default=Path("results/mro_ek_certificates"))
    parser.add_argument("--allow-diagnostic", action="store_true", help="Allow non-theorem diagnostic output when EK constants are missing.")
    args = parser.parse_args()
    raw, summary = run_certificates(
        Path(args.config),
        Path(args.certificate_config),
        args.rho,
        args.output_root,
        args.allow_diagnostic,
    )
    print(f"Wrote raw certificate records: {raw}")
    print(f"Wrote certificate summary: {summary}")


if __name__ == "__main__":
    main()
