from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SEED_SWEEP = ROOT / "results" / "seed_sweeps"
SUMMARY = SEED_SWEEP / "summary_mean_std.csv"
FIGDIR = ROOT / "Final_report" / "figures" / "experiments" / "seed_sweeps"

METHOD_LABELS = {
    "dualcore_cvxpy": "DUALCORE+CVXPy",
    "pafo": "PAFO",
}

STYLE = {
    "DUALCORE+CVXPy": dict(color="#1f77b4", marker="s"),
    "PAFO": dict(color="#2ca02c", marker="D"),
}

# Seed-sweep figures use the same model keys as summary_mean_std.csv.
EXPERIMENTS = [
    dict(
        model="svm",
        title="MNIST DRO-SVM",
        metric_label="Clean test accuracy",
        figure="seed_sweep_mnist_svm.pdf",
    ),
    dict(
        model="logistic",
        title="LETTER DRO-logistic",
        metric_label="Clean test accuracy",
        figure="seed_sweep_letter_logistic.pdf",
    ),
    dict(
        model="eps_regression",
        title="Superconductivity epsilon regression",
        metric_label="Clean test RMSE",
        figure="seed_sweep_superconductivity_eps.pdf",
    ),
    dict(
        model="huber_regression",
        title="Appliances Energy Huber regression",
        metric_label="Clean test RMSE",
        figure="seed_sweep_appliances_huber.pdf",
    ),
]


def _plot_with_band(ax, x, mean, std, label: str) -> None:
    style = STYLE[label]
    ax.plot(x, mean, label=label, linewidth=1.8, markersize=4.8, **style)
    ax.fill_between(x, mean - std, mean + std, color=style["color"], alpha=0.16, linewidth=0)


def plot_experiment(summary: pd.DataFrame, exp: dict) -> None:
    df = summary[summary["model"] == exp["model"]].copy()
    if df.empty:
        raise ValueError(f"No seed-sweep rows found for model={exp['model']!r}")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), constrained_layout=True)
    for method, label in METHOD_LABELS.items():
        part = df[df["method"] == method].sort_values("rho")
        if part.empty:
            raise ValueError(f"No rows found for model={exp['model']!r}, method={method!r}")
        x = part["rho"].to_numpy(dtype=float)
        metric_mean = part["metric_mean"].to_numpy(dtype=float)
        metric_std = part["metric_std"].fillna(0.0).to_numpy(dtype=float)
        runtime_mean = part["runtime_mean"].to_numpy(dtype=float)
        runtime_std = part["runtime_std"].fillna(0.0).to_numpy(dtype=float)
        _plot_with_band(axes[0], x, metric_mean, metric_std, label)
        _plot_with_band(axes[1], x, runtime_mean, runtime_std, label)

    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xlabel(r"$\rho$")
    axes[1].set_xlabel(r"$\rho$")
    axes[0].set_ylabel(exp["metric_label"])
    axes[1].set_ylabel("Runtime (s)")
    axes[0].set_title("(a) Mean predictive performance")
    axes[1].set_title("(b) Mean runtime")
    axes[0].grid(True, alpha=0.25)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(exp["title"], fontsize=11)

    out = FIGDIR / exp["figure"]
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")
    print(f"Wrote {out.with_suffix('.png')}")


def main() -> None:
    if not SUMMARY.exists():
        raise FileNotFoundError(f"Missing seed-sweep summary: {SUMMARY}")
    FIGDIR.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(SUMMARY)
    for exp in EXPERIMENTS:
        plot_experiment(summary, exp)


if __name__ == "__main__":
    main()
