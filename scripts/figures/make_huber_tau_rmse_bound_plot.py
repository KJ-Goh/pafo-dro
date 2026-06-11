from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "huber_tau_certificate_sweep.csv"
DEFAULT_OUTPUT = ROOT / "Final_report" / "figures" / "experiments" / "huber_tau_rmse_vs_risk_bound.pdf"
BOUND_COL = "p2l_bound_delta_0p05"
RMSE_COL = "test_rmse_orig"


def _tau_label(values: list[float]) -> str:
    formatted = [f"{v:g}" for v in values]
    if len(formatted) == 1:
        return f"tau={formatted[0]}"
    return "tau in {" + ", ".join(formatted) + "}"


def _label_position(bound: float, rmse: float, taus: list[float]) -> tuple[float, float]:
    tau_key = tuple(round(float(t), 8) for t in taus)
    if tau_key == (0.03,):
        return bound - 0.01, rmse + 1.35
    if tau_key == (0.06,):
        return bound - 0.01, rmse + 1.25
    if tau_key == (0.12,):
        return bound + 0.055, rmse + 1.5
    if tau_key == (0.24, 0.5, 1.0):
        return bound + 0.08, rmse + 1.65
    if tau_key == (2.0,):
        return bound + 0.01, rmse + 1.2
    return bound, rmse + 1.0


def make_plot(input_csv: Path, output_path: Path) -> None:
    df = pd.read_csv(input_csv)
    required = {"tau", BOUND_COL, RMSE_COL}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {input_csv}: {sorted(missing)}")

    plot_df = df[["tau", BOUND_COL, RMSE_COL]].copy()
    plot_df = plot_df.dropna().sort_values(BOUND_COL, ascending=False)

    grouped = (
        plot_df.groupby([BOUND_COL, RMSE_COL], sort=False)["tau"]
        .apply(lambda s: sorted(float(x) for x in s))
        .reset_index()
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.8, 6.8))

    line_df = grouped.sort_values(BOUND_COL, ascending=False)
    ax.plot(
        line_df[BOUND_COL],
        line_df[RMSE_COL],
        color="#1f77b4",
        marker="o",
        linewidth=2.2,
        markersize=12,
    )

    for _, row in grouped.iterrows():
        bound = float(row[BOUND_COL])
        rmse = float(row[RMSE_COL])
        label_x, label_y = _label_position(bound, rmse, row["tau"])
        ax.annotate(
            _tau_label(row["tau"]),
            xy=(bound, rmse),
            xytext=(label_x, label_y),
            textcoords="data",
            fontsize=12,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
        )

    ax.invert_xaxis()
    ax.set_ylim(98.4, 129.4)
    ax.set_title("Prediction-certificate trade-off under varying stopping threshold", fontsize=20, pad=16)
    ax.set_xlabel("P2L risk bound at delta = 0.05", fontsize=14)
    ax.set_ylabel("Clean-test RMSE", fontsize=14)
    ax.grid(True, alpha=0.28)

    fig.tight_layout()
    fig.savefig(output_path)
    fig.savefig(output_path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"Wrote {output_path}")
    print(f"Wrote {output_path.with_suffix('.png')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Huber clean-test RMSE against P2L risk bound by tau.")
    parser.add_argument("--input-csv", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    make_plot(Path(args.input_csv), Path(args.output))


if __name__ == "__main__":
    main()
