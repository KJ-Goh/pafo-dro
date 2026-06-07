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

if str(ROOT) not in sys.path:

    sys.path.insert(0, str(ROOT))

if str(Path(__file__).resolve().parent) not in sys.path:

    sys.path.insert(0, str(Path(__file__).resolve().parent))


from p2l_bounds import p2l_epsilon_bar

from pafo_dro.experiments.runner import normalize_config

from pafo_dro.models import get_model


DEFAULT_TAU_GRID = [0.03, 0.06, 0.12, 0.24, 0.5, 1.0, 2.0]

DEFAULT_RHO = 1e-2

DEFAULT_DELTA = 0.05


def _load_config(path: Path) -> dict[str, Any]:

    with path.open("r", encoding="utf-8") as f:

        return yaml.safe_load(f)


def _attack_seed(cfg: dict[str, Any]) -> int | str:

    attack = cfg.get("dataset", {}).get("attack", {})

    return attack.get("seed", "")


def _blank_diagnostics() -> dict[str, str]:

    return {

        "max_remaining_score": "",

        "train_frac_above_tau": "",

        "test_frac_above_tau": "",

    }


def run_tau_sweep(

    config_path: Path,

    tau_grid: list[float],

    rho: float,

    certificate_delta: float,

) -> pd.DataFrame:

    base_cfg = normalize_config(_load_config(config_path))

    if base_cfg["model"]["name"] != "huber_regression":

        raise ValueError("This certificate sweep is Huber-only; expected model.name=huber_regression.")


    model = get_model("huber_regression")

    data = model.load_dataset(base_cfg)

    rows: list[dict[str, Any]] = []


    for tau in tau_grid:

        cfg = copy.deepcopy(base_cfg)

        cfg["methods"] = ["pafo"]

        cfg["hyperparameters"] = dict(cfg.get("hyperparameters", {}))

        cfg["hyperparameters"]["tau_score"] = float(tau)

        cfg["experiment"] = dict(cfg.get("experiment", {}))


        print(f"[huber tau certificate] rho={rho:.6g} tau={tau:g}")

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

            "p2l_bound_delta_0p05": float(bound),

            "test_rmse_orig": row.get("test_rmse_orig", ""),

            "test_mae_orig": row.get("test_mae_orig", ""),

            "test_r2": row.get("test_r2", ""),

            "time_total": row.get("time_total", ""),

            "time_score": row.get("time_score", ""),

            "time_select": row.get("time_select", ""),

            "time_polish": row.get("time_polish", ""),

            "outer_iters": row.get("outer_iters", ""),

            "avg_batch": row.get("avg_batch", ""),

        }

        out.update(_blank_diagnostics())

        rows.append(out)

        print(

            "  "

            f"T={out['T_size']} ratio={out['T_ratio']:.3f} "

            f"bound={out['p2l_bound_delta_0p05']:.6f} "

            f"rmse={float(out['test_rmse_orig']):.6f} "

            f"time={float(out['time_total']):.3f}s"

        )


    return pd.DataFrame(rows)


def write_tradeoff_plot(df: pd.DataFrame, path: Path) -> None:

    plot_df = df.sort_values("tau")

    path.parent.mkdir(parents=True, exist_ok=True)


    fig, ax1 = plt.subplots(figsize=(6.5, 4.0))

    ax1.plot(plot_df["tau"], plot_df["T_ratio"], marker="o", label=r"$|T|/N$")

    ax1.set_xscale("log")

    ax1.set_xlabel(r"Stopping threshold $\tau$")

    ax1.set_ylabel(r"Selected-set ratio $|T|/N$")

    ax1.grid(True, alpha=0.25)


    ax2 = ax1.twinx()

    ax2.plot(

        plot_df["tau"],

        plot_df["p2l_bound_delta_0p05"],

        marker="s",

        linestyle="--",

        color="#d62728",

        label=r"$\bar{\varepsilon}(|T|,0.05)$",

    )

    ax2.set_ylabel(r"P2L bound $\bar{\varepsilon}$")


    lines_1, labels_1 = ax1.get_legend_handles_labels()

    lines_2, labels_2 = ax2.get_legend_handles_labels()

    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best", frameon=False)


    fig.tight_layout()

    fig.savefig(path)

    fig.savefig(path.with_suffix(".png"), dpi=200)

    plt.close(fig)

    print(f"Wrote {path}")

    print(f"Wrote {path.with_suffix('.png')}")


def main() -> None:

    parser = argparse.ArgumentParser(description="Run the Huber tau/certificate tradeoff sweep.")

    parser.add_argument("--config", default="configs/huber_appliances_energy.yaml")

    parser.add_argument("--rho", type=float, default=DEFAULT_RHO)

    parser.add_argument("--tau-grid", nargs="*", type=float, default=DEFAULT_TAU_GRID)

    parser.add_argument("--certificate-delta", type=float, default=DEFAULT_DELTA)

    parser.add_argument("--output-csv", default="results/huber_tau_certificate_sweep.csv")

    parser.add_argument(

        "--plot",

        default="Final_report/figures/experiments/huber_tau_certificate_tradeoff.pdf",

        help="Set to an empty string to skip plotting.",

    )

    args = parser.parse_args()


    csv_path = Path(args.output_csv)

    plot_path = Path(args.plot) if args.plot else None


    df = run_tau_sweep(

        config_path=Path(args.config),

        tau_grid=[float(x) for x in args.tau_grid],

        rho=float(args.rho),

        certificate_delta=float(args.certificate_delta),

    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(csv_path, index=False)

    print(f"Wrote {csv_path}")


    if plot_path is not None:

        write_tradeoff_plot(df, plot_path)


if __name__ == "__main__":

    main()

