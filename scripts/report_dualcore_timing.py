#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PHASE_COLUMNS = [
    "time_total",
    "time_coreset_construct",
    "time_coreset_anchor",
    "time_coreset_anchor_solve",
    "time_coreset_layer",
    "time_weighted_solve",
    "time_dualcore_overhead",
]


def _with_compat_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "time_coreset_construct" not in out.columns:
        construct = pd.to_numeric(out.get("time_construct", 0.0), errors="coerce").fillna(0.0)
        score = pd.to_numeric(out.get("time_score", 0.0), errors="coerce").fillna(0.0)
        out["time_coreset_construct"] = construct.where(construct > 0.0, score)
    if "time_coreset_anchor" not in out.columns:
        out["time_coreset_anchor"] = out.get("time_anchor", 0.0)
    if "time_coreset_anchor_solve" not in out.columns:
        out["time_coreset_anchor_solve"] = out.get("time_anchor", 0.0)
    if "time_coreset_layer" not in out.columns:
        out["time_coreset_layer"] = out.get("time_layer", 0.0)
    if "time_weighted_solve" not in out.columns:
        out["time_weighted_solve"] = out.get("time_solve", 0.0)
    if "time_dualcore_overhead" not in out.columns:
        total = pd.to_numeric(out.get("time_total", 0.0), errors="coerce").fillna(0.0)
        construct = pd.to_numeric(out["time_coreset_construct"], errors="coerce").fillna(0.0)
        solve = pd.to_numeric(out["time_weighted_solve"], errors="coerce").fillna(0.0)
        out["time_dualcore_overhead"] = (total - construct - solve).clip(lower=0.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize DUALCORE+CVXPy phase timing from a results CSV.")
    parser.add_argument("results_csv", help="Path to an experiment results.csv file.")
    parser.add_argument("--output", help="Optional CSV path for the dualcore timing rows.")
    args = parser.parse_args()

    df = pd.read_csv(args.results_csv)
    df = _with_compat_columns(df)
    dual = df[df["method"] == "dualcore_cvxpy"].copy()
    if dual.empty:
        raise RuntimeError(f"No dualcore_cvxpy rows found in {args.results_csv}.")

    display_cols = ["dataset", "model", "rho", *PHASE_COLUMNS]
    display = dual[display_cols].copy()
    for col in PHASE_COLUMNS:
        display[col] = pd.to_numeric(display[col], errors="coerce").fillna(0.0)

    print(display.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    means = display[PHASE_COLUMNS].mean()
    print("\nMean phase times:")
    for col, value in means.items():
        print(f"  {col}: {value:.6f}s")

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        display.to_csv(output, index=False)
        print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
