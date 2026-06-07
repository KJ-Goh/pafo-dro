from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "Final_report"
FIGDIR = REPORT / "figures" / "experiments"

METHODS = {
    "full_cvxpy": "Full-CVXPy",
    "dualcore_cvxpy": "DUALCORE+CVXPy",
    "p2l_cvxpy": "P2L+CVXPy",
    "pafo": "PAFO",
}

STYLE = {
    "Full-CVXPy": dict(color="#333333", marker="o"),
    "DUALCORE+CVXPy": dict(color="#1f77b4", marker="s"),
    "P2L+CVXPy": dict(color="#ff7f0e", marker="^"),
    "PAFO": dict(color="#2ca02c", marker="D"),
}

# Figure definitions bind each retained result CSV to its plotted metric.
EXPERIMENTS = [
    dict(
        key="mnist_svm",
        title="MNIST DRO-SVM",
        family="Classification",
        path=ROOT / "results" / "svm_mnist_preferent" / "results.csv",
        metric_col="test_acc",
        metric_label="Clean test accuracy",
        predictive="accuracy",
        better="higher",
        figure="mnist_svm_results.pdf",
        runtime_yscale="log",
        appendix_label="tab:appendix-mnist-svm",
        caption="Full per-\\(\\rho\\) results for MNIST DRO-SVM.",
    ),
    dict(
        key="letter_logistic",
        title="LETTER DRO-logistic",
        family="Classification",
        path=ROOT / "results" / "logistic_letter_ij_preferent_pafo" / "results.csv",
        metric_col="test_acc",
        metric_label="Clean test accuracy",
        predictive="accuracy",
        better="higher",
        figure="letter_logistic_results.pdf",
        appendix_label="tab:appendix-letter-logistic",
        caption="Full per-\\(\\rho\\) results for LETTER DRO-logistic.",
    ),
    dict(
        key="superconductivity_eps",
        title="Superconductivity epsilon regression",
        family="Regression",
        path=ROOT / "results" / "eps_superconductivity" / "results.csv",
        metric_col="test_rmse_orig",
        metric_label="Clean test RMSE",
        predictive="RMSE",
        better="lower",
        figure="superconductivity_eps_results.pdf",
        appendix_label="tab:appendix-superconductivity-eps",
        caption="Full per-\\(\\rho\\) results for Superconductivity epsilon-insensitive regression.",
    ),
    dict(
        key="appliances_huber",
        title="Appliances Energy Huber regression",
        family="Regression",
        path=ROOT / "results" / "huber_appliances_energy_preferent_pafo" / "results.csv",
        metric_col="test_rmse_orig",
        metric_label="Clean test RMSE",
        predictive="RMSE",
        better="lower",
        figure="appliances_huber_results.pdf",
        appendix_label="tab:appendix-appliances-huber",
        caption="Full per-\\(\\rho\\) results for Appliances Energy Huber regression.",
    ),
]


def load_experiment(exp: dict) -> pd.DataFrame:
    df = pd.read_csv(exp["path"])
    df = df[df["method"].isin(METHODS)].copy()
    df["method_label"] = df["method"].map(METHODS)
    return df


def fmt_float(x: float, digits: int = 3) -> str:
    return f"{float(x):.{digits}f}"


def fmt_rho(x: float) -> str:
    return f"{float(x):.1e}"


def win_counts(df: pd.DataFrame, exp: dict) -> dict[str, int]:
    pred_win = pred_tie = pred_loss = time_win = time_tie = time_loss = 0
    for _, g in df.groupby("rho"):
        dual = g[g["method"] == "dualcore_cvxpy"].iloc[0]
        pafo = g[g["method"] == "pafo"].iloc[0]
        if exp["better"] == "higher":
            pred_diff = pafo[exp["metric_col"]] - dual[exp["metric_col"]]
        else:
            pred_diff = dual[exp["metric_col"]] - pafo[exp["metric_col"]]
        time_diff = dual["time_total"] - pafo["time_total"]
        pred_win += int(pred_diff > 1e-12)
        pred_tie += int(abs(pred_diff) <= 1e-12)
        pred_loss += int(pred_diff < -1e-12)
        time_win += int(time_diff > 1e-12)
        time_tie += int(abs(time_diff) <= 1e-12)
        time_loss += int(time_diff < -1e-12)
    return {
        "n": int(df["rho"].nunique()),
        "pred_win": pred_win,
        "pred_tie": pred_tie,
        "pred_loss": pred_loss,
        "time_win": time_win,
        "time_tie": time_tie,
        "time_loss": time_loss,
    }


def plot_result(exp: dict, df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), constrained_layout=True)
    for method in METHODS.values():
        part = df[df["method_label"] == method].sort_values("rho")
        style = STYLE[method]
        axes[0].plot(part["rho"], part[exp["metric_col"]], label=method, linewidth=1.8, markersize=4.8, **style)
        axes[1].plot(part["rho"], part["time_total"], label=method, linewidth=1.8, markersize=4.8, **style)
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    if exp.get("runtime_yscale") == "log":
        axes[1].set_yscale("log")
    axes[0].set_xlabel(r"$\rho$")
    axes[1].set_xlabel(r"$\rho$")
    axes[0].set_ylabel(exp["metric_label"])
    axes[1].set_ylabel("Runtime (s)")
    axes[0].grid(True, alpha=0.25)
    axes[1].grid(True, alpha=0.25)
    axes[0].set_title("(a) Predictive performance")
    axes[1].set_title("(b) Runtime")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(FIGDIR / exp["figure"])
    plt.close(fig)


def draw_box(ax, xy, w, h, text, fc="#f5f5f5"):
    rect = plt.Rectangle(xy, w, h, facecolor=fc, edgecolor="#333333", linewidth=1.2)
    ax.add_patch(rect)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))


def plot_protocol() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.1))
    ax.axis("off")
    boxes = [
        ((0.03, 0.55), "Clean dataset"),
        ((0.22, 0.55), "Train/test split"),
        ((0.41, 0.72), "Training attack\nor corruption"),
        ((0.61, 0.72), "Train methods\nFull-CVXPy\nDUALCORE+CVXPy\nP2L+CVXPy\nPAFO"),
        ((0.82, 0.55), "Clean-test\nmetrics\nAccuracy/RMSE\nRuntime"),
        ((0.41, 0.28), "Clean test split\nbypasses attack"),
    ]
    for xy, text in boxes:
        draw_box(ax, xy, 0.15, 0.18 if "Train methods" not in text else 0.26, text, "#eef5ff" if "attack" in text else "#f7f7f7")
    arrow(ax, (0.18, 0.64), (0.22, 0.64))
    arrow(ax, (0.37, 0.68), (0.41, 0.79))
    arrow(ax, (0.56, 0.81), (0.61, 0.83))
    arrow(ax, (0.76, 0.80), (0.82, 0.64))
    arrow(ax, (0.37, 0.60), (0.41, 0.37))
    arrow(ax, (0.56, 0.37), (0.82, 0.58))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.15, 1)
    fig.savefig(FIGDIR / "evaluation_protocol.pdf")
    plt.close(fig)


def plot_classification_attack() -> None:
    rng = np.random.default_rng(4)
    x1 = rng.normal([-1.0, 0.25], [0.45, 0.35], size=(34, 2))
    x2 = rng.normal([1.0, -0.2], [0.45, 0.35], size=(34, 2))
    pts = np.vstack([x1, x2])
    y = np.r_[np.ones(len(x1)), -np.ones(len(x2))]
    margins = y * (pts[:, 1] - 0.25 * pts[:, 0])
    flip = np.argsort(margins)[:8]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4), constrained_layout=True)
    for ax, after in zip(axes, [False, True]):
        yy = y.copy()
        if after:
            yy[flip] *= -1
        ax.scatter(pts[yy == 1, 0], pts[yy == 1, 1], marker="o", color="#1f77b4", label="Class +1")
        ax.scatter(pts[yy == -1, 0], pts[yy == -1, 1], marker="x", color="#d62728", label="Class -1")
        ax.scatter(pts[flip, 0], pts[flip, 1], s=120, facecolors="none", edgecolors="#2ca02c", linewidths=1.6, label="Selected")
        xs = np.linspace(-2.2, 2.2, 100)
        ax.plot(xs, 0.25 * xs, color="#333333", lw=1.2)
        ax.plot(xs, 0.25 * xs + 0.28, color="#999999", lw=0.9, ls="--")
        ax.plot(xs, 0.25 * xs - 0.28, color="#999999", lw=0.9, ls="--")
        ax.set_xlim(-2.3, 2.3)
        ax.set_ylim(-1.6, 1.6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("(a) Before attack" if not after else "(b) After boundary label flip")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(FIGDIR / "classification_boundary_flip.pdf")
    plt.close(fig)


def plot_regression_attacks() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), constrained_layout=True)
    ax = axes[0]
    x = np.linspace(0, 1, 80)
    yhat = 0.5 + 1.8 * x
    eps = 0.22
    ax.plot(x, yhat, color="#333333", label="Reference fit")
    ax.fill_between(x, yhat - eps, yhat + eps, color="#cccccc", alpha=0.35, label=r"$\epsilon$-tube")
    xs = np.array([0.18, 0.36, 0.63, 0.80])
    ys = 0.5 + 1.8 * xs + np.array([eps * 0.92, -eps * 1.05, eps * 0.98, -eps * 0.88])
    ax.scatter(xs, ys, color="#1f77b4")
    for xi, yi in zip(xs, ys):
        direction = 0.35 if yi > 0.5 + 1.8 * xi else -0.35
        ax.annotate("", xy=(xi, yi + direction), xytext=(xi, yi), arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))
    ax.set_title(r"(a) Tube-boundary target attack")
    ax.set_xlabel("Feature schematic")
    ax.set_ylabel("Target")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    r = np.linspace(-2.5, 2.5, 300)
    delta = 1.0
    loss = np.where(np.abs(r) <= delta, 0.5 * r**2, delta * np.abs(r) - 0.5 * delta**2)
    ax.plot(r, loss, color="#333333")
    ax.axvline(-delta, color="#999999", ls="--")
    ax.axvline(delta, color="#999999", ls="--")
    near = np.array([-1.05, -0.92, 0.95, 1.08])
    ax.scatter(near, np.where(np.abs(near) <= delta, 0.5 * near**2, np.abs(near) - 0.5), color="#1f77b4")
    for ri in near:
        target = ri - 0.55 if ri < 0 else ri + 0.55
        ax.annotate("", xy=(target, np.interp(target, r, loss)), xytext=(ri, np.interp(ri, r, loss)), arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))
    ax.set_title(r"(b) Huber-boundary target attack")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Huber loss")
    fig.savefig(FIGDIR / "regression_boundary_attacks.pdf")
    plt.close(fig)


def plot_workflow() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.3))
    ax.axis("off")
    dual = ["Uniform\nanchor solve", "Query scores\n/layer sampling", "Weighted\ncoreset C", "CVXPy solve\non C"]
    pafo = ["Warm start", "Active score\ncomputation", "Online active-\nset growth", "First-order\nupdates", "Lightweight\npolish"]
    for i, text in enumerate(dual):
        x = 0.05 + i * 0.22
        draw_box(ax, (x, 0.62), 0.15, 0.18, text, "#eef5ff")
        if i < len(dual) - 1:
            arrow(ax, (x + 0.15, 0.71), (x + 0.22, 0.71))
    for i, text in enumerate(pafo):
        x = 0.03 + i * 0.19
        draw_box(ax, (x, 0.22), 0.14, 0.18, text, "#eff8ef")
        if i < len(pafo) - 1:
            arrow(ax, (x + 0.14, 0.31), (x + 0.19, 0.31))
    ax.text(0.01, 0.86, "DUALCORE+CVXPy", fontsize=10, weight="bold")
    ax.text(0.01, 0.46, "PAFO", fontsize=10, weight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 0.95)
    fig.savefig(FIGDIR / "method_workflow.pdf")
    plt.close(fig)


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    plot_protocol()
    plot_classification_attack()
    plot_regression_attacks()
    plot_workflow()

    for exp in EXPERIMENTS:
        df = load_experiment(exp)
        plot_result(exp, df)

    for exp in EXPERIMENTS:
        print(f"Wrote {FIGDIR / exp['figure']}")


if __name__ == "__main__":
    main()
