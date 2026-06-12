#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from p2l_bounds import p2l_epsilon_bar
from pafo_dro.experiments.runner import normalize_config
from pafo_dro.models import get_model


DEFAULT_TAU_GRID = [0.005, 0.01, 0.02, 0.64]
DEFAULT_RHO = 1e-3
DEFAULT_DELTA = 0.05
DEFAULT_CONFIG = "configs/eps_superconductivity.yaml"
DEFAULT_OUTPUT_CSV = "results/eps_tau_certificate_sweep.csv"
DEFAULT_PLOT = "Final_report/figures/experiments/eps_tau_rmse_vs_risk_bound.pdf"
BOUND_COL = "p2l_bound_delta_0p05"
RMSE_COL = "test_rmse_orig"


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _attack_seed(cfg: dict[str, Any]) -> int | str:
    attack = cfg.get("dataset", {}).get("attack", {})
    return attack.get("seed", "")


def _bound_column(delta: float) -> str:
    suffix = str(float(delta)).replace(".", "p")
    return f"p2l_bound_delta_{suffix}"


def run_tau_sweep(config_path: Path, tau_grid: list[float], rho: float, certificate_delta: float) -> pd.DataFrame:
    base_cfg = normalize_config(_load_config(config_path))
    if base_cfg["model"]["name"] != "eps_regression":
        raise ValueError("This certificate sweep is epsilon-regression-only; expected model.name=eps_regression.")

    model = get_model("eps_regression")
    data = model.load_dataset(base_cfg)
    bound_col = _bound_column(certificate_delta)
    rows: list[dict[str, Any]] = []

    for tau in tau_grid:
        cfg = copy.deepcopy(base_cfg)
        cfg["methods"] = ["pafo"]
        cfg["hyperparameters"] = dict(cfg.get("hyperparameters", {}))
        cfg["hyperparameters"]["tau_score"] = float(tau)
        cfg["experiment"] = dict(cfg.get("experiment", {}))

        print(f"[epsilon tau certificate] rho={rho:.6g} tau={tau:g}")
        row = model.run_method("pafo", data, float(rho), cfg)
        k = int(row.get("T_size", 0))
        n = int(row.get("N_train", data.n_train))
        bound = p2l_epsilon_bar(k=k, N=n, delta=certificate_delta)

        out = {
            "tau": float(tau),
            "rho": float(rho),
            "seed": int(cfg["experiment"].get("seed", 0)),
            "attack_seed": _attack_seed(cfg),
            "N_train": n,
            "N_test": int(row.get("N_test", data.n_test)),
            "T_size": k,
            "T_ratio": float(row.get("T_ratio", k / n if n else 0.0)),
            bound_col: float(bound),
            "test_rmse": row.get("test_rmse", ""),
            "test_rmse_orig": row.get("test_rmse_orig", ""),
            "test_mae": row.get("test_mae", ""),
            "test_mae_orig": row.get("test_mae_orig", ""),
            "test_r2": row.get("test_r2", ""),
            "test_tube_violation_frac": row.get("test_tube_violation_frac", ""),
            "time_total": row.get("time_total", ""),
            "time_score": row.get("time_score", ""),
            "time_select": row.get("time_select", ""),
            "time_polish": row.get("time_polish", ""),
            "outer_iters": row.get("outer_iters", ""),
            "avg_batch": row.get("avg_batch", ""),
        }
        rows.append(out)
        print(
            "  "
            f"T={out['T_size']} ratio={out['T_ratio']:.3f} "
            f"bound={out[bound_col]:.6f} "
            f"rmse={float(out['test_rmse_orig']):.6f} "
            f"time={float(out['time_total']):.3f}s"
        )

    return pd.DataFrame(rows)


def _tau_label(values: list[float]) -> str:
    formatted = [f"{v:g}" for v in values]
    if len(formatted) == 1:
        return f"tau={formatted[0]}"
    return "tau in {" + ", ".join(formatted) + "}"


def _label_offset(index: int) -> tuple[int, int]:
    offsets = [
        (12, 12),
        (-12, 14),
        (14, -18),
        (-14, -20),
        (18, 22),
        (-18, 24),
        (20, -24),
        (-20, -26),
    ]
    return offsets[index % len(offsets)]


def write_rmse_bound_plot(df: pd.DataFrame, output_path: Path, certificate_delta: float) -> None:
    bound_col = _bound_column(certificate_delta)
    required = {"tau", bound_col, RMSE_COL}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for plotting: {sorted(missing)}")

    plot_df = df[["tau", bound_col, RMSE_COL]].copy()
    plot_df = plot_df.dropna().sort_values(bound_col, ascending=False)
    grouped = (
        plot_df.groupby([bound_col, RMSE_COL], sort=False)["tau"]
        .apply(lambda s: sorted(float(x) for x in s))
        .reset_index()
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.8, 6.8))
    line_df = grouped.sort_values(bound_col, ascending=False)
    ax.plot(
        line_df[bound_col],
        line_df[RMSE_COL],
        color="#1f77b4",
        marker="o",
        linewidth=2.2,
        markersize=10,
    )

    for idx, row in grouped.reset_index(drop=True).iterrows():
        dx, dy = _label_offset(int(idx))
        ha = "left" if dx >= 0 else "right"
        va = "bottom" if dy >= 0 else "top"
        ax.annotate(
            _tau_label(row["tau"]),
            xy=(float(row[bound_col]), float(row[RMSE_COL])),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=12,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )

    ax.invert_xaxis()
    ax.set_title("Prediction-certificate trade-off under varying stopping threshold", fontsize=20, pad=16)
    ax.set_xlabel(f"P2L risk bound at delta = {certificate_delta:g}", fontsize=14)
    ax.set_ylabel("Clean-test RMSE", fontsize=14)
    ax.grid(True, alpha=0.28)

    fig.tight_layout()
    fig.savefig(output_path)
    fig.savefig(output_path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"Wrote {output_path}")
    print(f"Wrote {output_path.with_suffix('.png')}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the epsilon-regression tau/certificate sweep and plot RMSE against P2L risk bound."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--rho", type=float, default=DEFAULT_RHO)
    parser.add_argument("--tau-grid", nargs="*", type=float, default=DEFAULT_TAU_GRID)
    parser.add_argument("--certificate-delta", type=float, default=DEFAULT_DELTA)
    parser.add_argument("--output-csv", default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--plot", default=DEFAULT_PLOT, help="Set to an empty string to skip plotting.")
    args = parser.parse_args()

    df = run_tau_sweep(
        config_path=Path(args.config),
        tau_grid=[float(x) for x in args.tau_grid],
        rho=float(args.rho),
        certificate_delta=float(args.certificate_delta),
    )

    csv_path = Path(args.output_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

    if args.plot:
        write_rmse_bound_plot(df, Path(args.plot), certificate_delta=float(args.certificate_delta))


if __name__ == "__main__":
    main()
