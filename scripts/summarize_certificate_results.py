#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_TASKS = (
    "logistic_letter_ij",
    "svm_mnist",
    "huber_appliances_energy",
    "eps_superconductivity",
)


def _truth_count(df: pd.DataFrame, column: str) -> int:
    if column not in df:
        return 0
    return int(df[column].fillna(False).astype(bool).sum())


def _numeric_range(df: pd.DataFrame, column: str) -> dict[str, float | None]:
    if column not in df:
        return {"min": None, "max": None}
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        return {"min": None, "max": None}
    return {"min": float(values.min()), "max": float(values.max())}


def _mean_gap(df: pd.DataFrame, left: str, right: str) -> float | None:
    if left not in df or right not in df:
        return None
    gap = pd.to_numeric(df[left], errors="coerce") - pd.to_numeric(df[right], errors="coerce")
    gap = gap.dropna()
    if gap.empty:
        return None
    return float(gap.mean())


def _first_json_record(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        line = f.readline()
    return json.loads(line) if line else {}


def summarize_task(results_dir: Path, task: str) -> dict[str, Any]:
    task_dir = results_dir / task
    csv_path = task_dir / "certificate_results.csv"
    jsonl_path = task_dir / "certificate_results.jsonl"
    df = pd.read_csv(csv_path)
    first_record = _first_json_record(jsonl_path)
    rows = int(len(df))
    out: dict[str, Any] = {
        "task": task,
        "csv": str(csv_path),
        "jsonl": str(jsonl_path),
        "rows": rows,
        "pafo_valid": _truth_count(df, "pafo_valid"),
        "pafo_bound": _numeric_range(df, "pafo_bound"),
        "pafo_confidence": _numeric_range(df, "pafo_confidence"),
        "parameter_boundary_hits": _truth_count(df, "parameter_boundary_hit"),
        "dualcore_parameter_boundary_hits": _truth_count(df, "dualcore_parameter_boundary_hit"),
        "mro_parameter_boundary_hits": _truth_count(df, "mro_parameter_boundary_hit"),
        "theta_norm": _numeric_range(df, "theta_norm"),
        "dualcore_theta_norm": _numeric_range(df, "dualcore_theta_norm"),
        "mro_theta_norm": _numeric_range(df, "mro_theta_norm"),
        "dualcore_certificate_valid": _truth_count(df, "certified_dualcore_valid"),
        "mro_certificate_valid": _truth_count(df, "mro_valid"),
        "gao_certificate_valid": _truth_count(df, "gao_valid"),
        "gao_mean_bound": _numeric_range(df, "gao_mean_bound"),
        "gao_ramp_bound": _numeric_range(df, "gao_ramp_bound"),
        "wins": {
            "dualcore_accuracy": _truth_count(df, "pafo_beats_dualcore_accuracy"),
            "mro_accuracy": _truth_count(df, "pafo_beats_mro_accuracy"),
            "dualcore_rmse": _truth_count(df, "pafo_beats_dualcore_rmse"),
            "mro_rmse": _truth_count(df, "pafo_beats_mro_rmse"),
            "dualcore_runtime": _truth_count(df, "pafo_beats_dualcore_runtime"),
            "mro_runtime": _truth_count(df, "pafo_beats_mro_runtime"),
        },
        "mean_gaps": {
            "pafo_minus_mro_accuracy": _mean_gap(df, "test_accuracy", "mro_test_accuracy"),
            "pafo_minus_dualcore_accuracy": _mean_gap(df, "test_accuracy", "dualcore_test_accuracy"),
            "pafo_minus_mro_rmse": _mean_gap(df, "test_rmse", "mro_test_rmse"),
            "pafo_minus_dualcore_rmse": _mean_gap(df, "test_rmse", "dualcore_test_rmse"),
        },
        "failure_reasons": {
            "dualcore": sorted(str(x) for x in df.get("certified_dualcore_failure_reason", pd.Series(dtype=str)).dropna().unique()),
            "mro": sorted(str(x) for x in df.get("mro_failure_reason", pd.Series(dtype=str)).dropna().unique()),
            "gao": sorted(str(x) for x in df.get("gao_failure_reason", pd.Series(dtype=str)).dropna().unique() if str(x)),
        },
        "deviations": sorted(str(x) for x in df.get("deviations", pd.Series(dtype=str)).dropna().unique()),
        "has_parameter_domain_manifest": bool(first_record.get("parameter_domain")),
        "has_support_manifest": bool(first_record.get("support")),
        "has_provenance": bool(first_record.get("provenance")),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize clean certificate benchmark outputs.")
    parser.add_argument("--results-dir", default="results/certified_benchmark_bounds")
    parser.add_argument("--output", default="results/certified_benchmark_bounds/summary.json")
    parser.add_argument("--tasks", nargs="*", default=list(DEFAULT_TASKS))
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    summary = {
        "track": "clean_certificate",
        "tasks": [summarize_task(results_dir, task) for task in args.tasks],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote certificate summary: {output}")


if __name__ == "__main__":
    main()
