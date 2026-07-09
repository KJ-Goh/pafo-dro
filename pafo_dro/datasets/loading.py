from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .base import DatasetBundle


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_data_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return project_root() / path


def _maybe_subsample(X: np.ndarray, y: np.ndarray, max_samples: int | None, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if max_samples is None or int(max_samples) >= X.shape[0]:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=int(max_samples), replace=False)
    return X[idx], y[idx]


def _maybe_clip_row_l2_norm(
    X_train: np.ndarray,
    X_test: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not bool(cfg.get("feature_row_l2_clip", False)):
        return X_train, X_test, {"feature_row_l2_clip": False}
    radius = float(cfg.get("feature_row_l2_radius", 1.0))
    if radius <= 0.0:
        raise ValueError("feature_row_l2_radius must be positive.")

    def clip(X: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1)
        scale = np.maximum(1.0, norms / radius)
        return X / scale[:, None]

    before_train = float(np.max(np.linalg.norm(X_train, axis=1))) if X_train.size else 0.0
    before_test = float(np.max(np.linalg.norm(X_test, axis=1))) if X_test.size else 0.0
    X_train = clip(np.asarray(X_train, dtype=np.float64))
    X_test = clip(np.asarray(X_test, dtype=np.float64))
    after_train = float(np.max(np.linalg.norm(X_train, axis=1))) if X_train.size else 0.0
    after_test = float(np.max(np.linalg.norm(X_test, axis=1))) if X_test.size else 0.0
    return X_train, X_test, {
        "feature_row_l2_clip": True,
        "feature_row_l2_radius": radius,
        "max_train_row_norm_before_clip": before_train,
        "max_test_row_norm_before_clip": before_test,
        "max_train_row_norm_after_clip": after_train,
        "max_test_row_norm_after_clip": after_test,
    }


def _standardized_regression_bundle(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict[str, Any],
) -> DatasetBundle:
    X, y = _maybe_subsample(X, y, cfg.get("max_samples"), cfg.get("seed", 0))
    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=cfg.get("test_size", 0.2), random_state=cfg.get("seed", 0)
    )

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_train = x_scaler.fit_transform(X_train)
    X_test = x_scaler.transform(X_test)
    y_train = y_scaler.fit_transform(y_train_raw.reshape(-1, 1)).reshape(-1)
    y_test = y_scaler.transform(y_test_raw.reshape(-1, 1)).reshape(-1)

    # Attacks are applied after scaling and only to the training split.
    attack = cfg.get("attack", {})
    attack_info: dict[str, Any] = {"attack_mode": "clean"}
    if attack.get("mode", "clean") != "clean":
        if name == "superconductivity":
            X_train, y_train, attack_info = apply_eps_regression_training_attack(
                X_train, y_train, epsilon=float(attack.get("epsilon", cfg.get("epsilon", 0.5))), **_attack_kwargs(attack)
            )
        elif name == "appliances_energy":
            X_train, y_train, attack_info = apply_huber_regression_training_attack(
                X_train, y_train, delta=float(attack.get("delta", cfg.get("delta", 1.0))), **_attack_kwargs(attack)
            )

    X_train, X_test, norm_info = _maybe_clip_row_l2_norm(X_train, X_test, cfg)
    return DatasetBundle(
        name=name,
        task="regression",
        X_train=np.asarray(X_train, dtype=np.float64),
        y_train=np.asarray(y_train, dtype=np.float64),
        X_test=np.asarray(X_test, dtype=np.float64),
        y_test=np.asarray(y_test, dtype=np.float64),
        y_train_raw=np.asarray(y_train_raw, dtype=np.float64).reshape(-1),
        y_test_raw=np.asarray(y_test_raw, dtype=np.float64).reshape(-1),
        target_mean=float(y_scaler.mean_[0]),
        target_std=float(y_scaler.scale_[0]),
        y_scaler=y_scaler,
        metadata={"attack": attack_info, "feature_norm": norm_info},
    )


def _attack_kwargs(attack: dict[str, Any]) -> dict[str, Any]:
    out = dict(attack)
    if "mode" in out:
        out["attack_mode"] = out.pop("mode")
    return out


def _fit_reference_least_squares(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> tuple[np.ndarray, float]:
    X_aug = np.column_stack([X, np.ones(X.shape[0])])
    reg = float(ridge) * np.eye(X_aug.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
    return theta[:-1].astype(np.float64), float(theta[-1])


def apply_eps_regression_training_attack(
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    attack_mode: str = "gaussian_tube_boundary_target",
    gaussian_feature_std: float = 0.25,
    random_target_fraction: float = 0.10,
    random_target_std: float = 2.0,
    tube_boundary_fraction: float = 0.10,
    tube_attack_strength: float | None = None,
    leverage_fraction: float = 0.10,
    leverage_target_strength: float = 2.0,
    outlier_fraction: float = 0.0,
    outlier_x_scale: float = 3.0,
    outlier_y_scale: float = 5.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    X_clean = np.asarray(X, dtype=np.float64)
    y_clean = np.asarray(y, dtype=np.float64).reshape(-1)
    X_corrupt = X_clean.copy()
    y_corrupt = y_clean.copy()
    n, d = X_corrupt.shape
    mode = str(attack_mode or "clean").lower()
    valid = {
        "clean", "gaussian", "random_target", "gaussian_random_target",
        "tube_boundary_target", "gaussian_tube_boundary_target", "leverage_target",
        "outlier_injection", "gaussian_tube_boundary_outlier",
    }
    if mode not in valid:
        raise ValueError(f"Unknown epsilon regression attack_mode={mode!r}")
    if tube_attack_strength is None:
        tube_attack_strength = max(2.0 * float(epsilon), 1.0)

    random_idx = np.array([], dtype=int)
    tube_idx = np.array([], dtype=int)
    leverage_idx = np.array([], dtype=int)
    num_outliers = 0
    ref_rmse = 0.0
    ref_tube_violation = 0.0

    if mode in {"tube_boundary_target", "gaussian_tube_boundary_target", "gaussian_tube_boundary_outlier"}:
        beta_ref, bias_ref = _fit_reference_least_squares(X_clean, y_clean)
        residuals_ref = X_clean @ beta_ref + bias_ref - y_clean
        ref_rmse = float(np.sqrt(np.mean(residuals_ref * residuals_ref)))
        ref_tube_violation = float(np.mean(np.abs(residuals_ref) > float(epsilon)))
        m = max(0, min(n, int(round(float(tube_boundary_fraction) * n))))
        if m > 0:
            # Tube-boundary corruption targets examples closest to the epsilon threshold.
            boundary_score = np.abs(np.abs(residuals_ref) - float(epsilon))
            tube_idx = np.argsort(boundary_score)[:m].astype(int)
            direction = np.sign(residuals_ref[tube_idx])
            direction[direction == 0.0] = rng.choice([-1.0, 1.0], size=int(np.sum(direction == 0.0)))
            y_corrupt[tube_idx] -= direction * float(tube_attack_strength)

    if mode in {"random_target", "gaussian_random_target"}:
        m = max(0, min(n, int(round(float(random_target_fraction) * n))))
        if m > 0:
            random_idx = rng.choice(n, size=m, replace=False).astype(int)
            y_corrupt[random_idx] += rng.normal(0.0, float(random_target_std), size=m)

    if mode == "leverage_target":
        m = max(0, min(n, int(round(float(leverage_fraction) * n))))
        if m > 0:
            leverage_idx = np.argsort(np.linalg.norm(X_clean, axis=1))[-m:].astype(int)
            y_corrupt[leverage_idx] += rng.choice([-1.0, 1.0], size=m) * float(leverage_target_strength)

    if mode in {"gaussian", "gaussian_random_target", "gaussian_tube_boundary_target", "gaussian_tube_boundary_outlier"}:
        if float(gaussian_feature_std) > 0.0:
            X_corrupt += rng.normal(0.0, float(gaussian_feature_std), size=X_corrupt.shape)

    if mode in {"outlier_injection", "gaussian_tube_boundary_outlier"}:
        num_outliers = max(0, int(round(float(outlier_fraction) * n)))
        if num_outliers > 0:
            X_corrupt = np.vstack([X_corrupt, rng.normal(0.0, float(outlier_x_scale), size=(num_outliers, d))])
            y_corrupt = np.concatenate([y_corrupt, rng.normal(0.0, float(outlier_y_scale), size=num_outliers)])

    return X_corrupt, y_corrupt, {
        "attack_mode": mode,
        "seed": int(seed),
        "gaussian_feature_std": float(gaussian_feature_std) if "gaussian" in mode else 0.0,
        "num_random_target_corruptions": int(random_idx.size),
        "num_tube_boundary_corruptions": int(tube_idx.size),
        "tube_attack_strength": float(tube_attack_strength) if tube_idx.size else 0.0,
        "num_leverage_corruptions": int(leverage_idx.size),
        "num_outliers": int(num_outliers),
        "reference_clean_rmse_std": float(ref_rmse),
        "reference_clean_tube_violation": float(ref_tube_violation),
    }


def apply_huber_regression_training_attack(
    X: np.ndarray,
    y: np.ndarray,
    delta: float,
    attack_mode: str = "gaussian_huber_boundary_target",
    gaussian_feature_std: float = 0.25,
    random_target_fraction: float = 0.0,
    random_target_std: float = 1.0,
    huber_boundary_fraction: float = 0.10,
    huber_attack_strength: float | None = None,
    leverage_fraction: float = 0.0,
    leverage_attack_strength: float = 1.0,
    outlier_fraction: float = 0.0,
    outlier_x_scale: float = 3.0,
    outlier_y_scale: float = 5.0,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    mode = str(attack_mode or "clean").lower()
    X_clean = np.asarray(X, dtype=np.float64)
    y_clean = np.asarray(y, dtype=np.float64).reshape(-1)
    X_corrupt = X_clean.copy()
    y_corrupt = y_clean.copy()
    n, d = X_corrupt.shape
    valid = {
        "clean", "gaussian", "random_target", "gaussian_random_target",
        "huber_boundary_target", "gaussian_huber_boundary_target", "leverage_target",
        "outlier_injection", "gaussian_huber_boundary_outlier",
    }
    if mode not in valid:
        raise ValueError(f"Unknown Huber regression attack_mode={mode!r}")
    beta_ref, bias_ref = _fit_reference_least_squares(X_clean, y_clean)
    resid_ref = X_clean @ beta_ref + bias_ref - y_clean
    ref_rmse = float(np.sqrt(np.mean(resid_ref * resid_ref)))
    ref_tail = float(np.mean(np.abs(resid_ref) > float(delta)))

    num_random_target = 0
    num_huber_boundary = 0
    num_leverage = 0
    num_outliers = 0

    if mode in {"gaussian", "gaussian_random_target", "gaussian_huber_boundary_target", "gaussian_huber_boundary_outlier"}:
        if float(gaussian_feature_std) > 0.0:
            X_corrupt += rng.normal(0.0, float(gaussian_feature_std), size=X_corrupt.shape)

    if mode in {"random_target", "gaussian_random_target"}:
        num_random_target = max(0, min(n, int(round(float(random_target_fraction) * n))))
        if num_random_target > 0:
            idx = rng.choice(n, size=num_random_target, replace=False)
            y_corrupt[idx] += rng.normal(0.0, float(random_target_std), size=num_random_target)

    if mode in {"huber_boundary_target", "gaussian_huber_boundary_target", "gaussian_huber_boundary_outlier"}:
        num_huber_boundary = max(0, min(n, int(round(float(huber_boundary_fraction) * n))))
        if num_huber_boundary > 0:
            # Huber-boundary corruption targets examples near the quadratic-to-linear transition.
            idx = np.argsort(np.abs(np.abs(resid_ref) - float(delta)))[:num_huber_boundary].astype(int)
            strength = float(huber_attack_strength) if huber_attack_strength is not None else max(2.0 * float(delta), 1.0)
            direction = np.sign(resid_ref[idx])
            direction[direction == 0.0] = rng.choice([-1.0, 1.0], size=int(np.sum(direction == 0.0)))
            y_corrupt[idx] -= direction * strength

    if mode == "leverage_target":
        num_leverage = max(0, min(n, int(round(float(leverage_fraction) * n))))
        if num_leverage > 0:
            idx = np.argsort(np.linalg.norm(X_clean, axis=1))[-num_leverage:]
            y_corrupt[idx] += rng.choice([-1.0, 1.0], size=num_leverage) * float(leverage_attack_strength)

    if mode in {"outlier_injection", "gaussian_huber_boundary_outlier"}:
        num_outliers = max(0, int(round(float(outlier_fraction) * n)))
        if num_outliers > 0:
            X_corrupt = np.vstack([X_corrupt, rng.normal(0.0, float(outlier_x_scale), size=(num_outliers, d))])
            y_corrupt = np.concatenate([y_corrupt, rng.normal(0.0, float(outlier_y_scale), size=num_outliers)])

    return X_corrupt, y_corrupt, {
        "attack_mode": mode,
        "gaussian_feature_std": float(gaussian_feature_std) if mode != "clean" else 0.0,
        "num_random_target": int(num_random_target),
        "num_huber_boundary": int(num_huber_boundary),
        "huber_attack_strength": float(huber_attack_strength) if huber_attack_strength is not None else max(2.0 * float(delta), 1.0),
        "num_leverage": int(num_leverage),
        "num_outliers": int(num_outliers),
        "seed": int(seed),
        "ref_rmse_std": float(ref_rmse),
        "ref_tail_frac": float(ref_tail),
    }


def _fit_hinge_direction(X: np.ndarray, y: np.ndarray, steps: int = 800, batch_size: int = 1024, lr0: float = 0.2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1], dtype=np.float64)
    bsz = min(int(batch_size), X.shape[0])
    for t in range(int(steps)):
        idx = rng.integers(0, X.shape[0], size=bsz)
        Xb = X[idx]
        yb = y[idx]
        active = yb * (Xb @ w) < 1.0
        grad = 1e-4 * w
        if np.any(active):
            grad -= (yb[active] @ Xb[active]) / max(1, bsz)
        w -= float(lr0) / np.sqrt(t + 1.0) * grad
    return w


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _fit_logistic_direction(X: np.ndarray, y: np.ndarray, steps: int = 600, lr: float = 0.2, l2: float = 1e-3) -> np.ndarray:
    w = np.zeros(X.shape[1], dtype=np.float64)
    for t in range(int(steps)):
        m = y * (X @ w)
        coeff = -y * _sigmoid(-m)
        grad = X.T @ coeff / max(1, X.shape[0]) + float(l2) * w
        w -= float(lr) / math.sqrt(t + 1.0) * grad
    return w


def apply_classification_training_attack(
    X: np.ndarray,
    y: np.ndarray,
    mode: str = "gaussian_boundary_label_flip",
    attack_mode: str | None = None,
    gaussian_noise_std: float = 1.0,
    random_label_flip_fraction: float = 0.10,
    boundary_label_flip_fraction: float = 0.10,
    seed: int = 123,
    reference: str = "hinge",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    X_clean = np.asarray(X, dtype=np.float64)
    y_clean = np.asarray(y, dtype=np.float64)
    X_corrupt = X_clean.copy()
    y_corrupt = y_clean.copy()
    mode = str(attack_mode if attack_mode is not None else mode or "clean").lower()
    valid = {"clean", "gaussian", "random_label_flip", "gaussian_label_flip", "boundary_label_flip", "gaussian_boundary_label_flip"}
    if mode not in valid:
        raise ValueError(f"Unknown classification attack mode={mode!r}")

    boundary_idx = np.array([], dtype=int)
    random_idx = np.array([], dtype=int)
    ref_acc = float("nan")
    if "boundary" in mode:
        w_ref = _fit_logistic_direction(X_clean, y_clean) if reference == "logistic" else _fit_hinge_direction(X_clean, y_clean, seed=seed + 17)
        ref_pred = np.sign(X_clean @ w_ref)
        ref_pred[ref_pred == 0.0] = 1.0
        ref_acc = float(np.mean(ref_pred == y_clean))
        m = max(0, min(y_clean.shape[0], int(round(float(boundary_label_flip_fraction) * y_clean.shape[0]))))
        if m > 0:
            margins = y_clean * (X_clean @ w_ref)
            boundary_idx = np.argsort(margins)[:m].astype(int)
            y_corrupt[boundary_idx] *= -1.0

    if mode in {"random_label_flip", "gaussian_label_flip"}:
        m = max(0, min(y_clean.shape[0], int(round(float(random_label_flip_fraction) * y_clean.shape[0]))))
        if m > 0:
            protected = np.zeros(y_clean.shape[0], dtype=bool)
            protected[boundary_idx] = True
            candidates = np.where(~protected)[0]
            if candidates.size < m:
                candidates = np.arange(y_clean.shape[0])
            random_idx = rng.choice(candidates, size=m, replace=False).astype(int)
            y_corrupt[random_idx] *= -1.0

    if "gaussian" in mode:
        X_corrupt += rng.normal(0.0, float(gaussian_noise_std), size=X_corrupt.shape)

    return X_corrupt, y_corrupt, {
        "attack_mode": mode,
        "gaussian_noise_std": float(gaussian_noise_std) if "gaussian" in mode else 0.0,
        "random_label_flip_fraction": float(random_label_flip_fraction) if random_idx.size else 0.0,
        "boundary_label_flip_fraction": float(boundary_label_flip_fraction) if boundary_idx.size else 0.0,
        "num_random_label_flips": int(random_idx.size),
        "num_boundary_label_flips": int(boundary_idx.size),
        "num_label_flips": int(random_idx.size + boundary_idx.size),
        "boundary_reference_train_acc": float(ref_acc),
        "seed": int(seed),
    }


def load_mnist_1v7(cfg: dict[str, Any]) -> DatasetBundle:
    path = resolve_data_path(cfg.get("local_path", "data/processed/mnist_1v7/mnist_1v7.npz"))
    data = np.load(path)
    X_train = data["X_train"].astype(np.float64) / 255.0
    X_test = data["X_test"].astype(np.float64) / 255.0
    y_train = data["y_train"].astype(np.float64)
    y_test = data["y_test"].astype(np.float64)

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0)
    std[std == 0.0] = 1.0
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    X_train, y_train = _maybe_subsample(X_train, y_train, cfg.get("max_samples"), cfg.get("seed", 0))
    if cfg.get("max_test_samples") is not None:
        X_test, y_test = _maybe_subsample(X_test, y_test, cfg.get("max_test_samples"), cfg.get("seed", 0) + 1)

    attack = cfg.get("attack", {})
    attack_info = {"attack_mode": "clean"}
    if attack.get("mode", "clean") != "clean":
        X_train, y_train, attack_info = apply_classification_training_attack(
            X_train, y_train, reference="hinge", **_attack_kwargs(attack)
        )
    X_train, X_test, norm_info = _maybe_clip_row_l2_norm(X_train, X_test, cfg)
    return DatasetBundle("mnist_1v7", "classification", X_train, y_train, X_test, y_test, metadata={"attack": attack_info, "feature_norm": norm_info})


def load_letter_ij(cfg: dict[str, Any]) -> DatasetBundle:
    path = resolve_data_path(cfg.get("local_path", "data/letter+recognition/letter-recognition.data"))
    rows: list[list[float]] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 17:
                labels.append(parts[0].upper())
                rows.append([float(v) for v in parts[1:17]])
    X_all = np.asarray(rows, dtype=np.float64)
    labels_all = np.asarray(labels)
    split = int(cfg.get("official_train_rows", 16000))
    train_all = np.arange(0, split)
    test_all = np.arange(split, X_all.shape[0])
    positive = str(cfg.get("positive_letter", "I")).upper()
    negative = str(cfg.get("negative_letter", "J")).upper()
    train_idx = train_all[np.isin(labels_all[train_all], [positive, negative])]
    test_idx = test_all[np.isin(labels_all[test_all], [positive, negative])]

    X_train_raw = X_all[train_idx]
    X_test_raw = X_all[test_idx]
    y_train = np.where(labels_all[train_idx] == positive, 1.0, -1.0).astype(np.float64)
    y_test = np.where(labels_all[test_idx] == positive, 1.0, -1.0).astype(np.float64)
    mu = X_train_raw.mean(axis=0)
    sd = X_train_raw.std(axis=0, ddof=0)
    sd[sd == 0.0] = 1.0
    X_train = (X_train_raw - mu) / sd
    X_test = (X_test_raw - mu) / sd

    attack = cfg.get("attack", {})
    attack_info = {"attack_mode": "clean"}
    if attack.get("mode", "clean") != "clean":
        X_train, y_train, attack_info = apply_classification_training_attack(
            X_train, y_train, reference="logistic", **_attack_kwargs(attack)
        )
    X_train, X_test, norm_info = _maybe_clip_row_l2_norm(X_train, X_test, cfg)
    return DatasetBundle("letter_ij", "classification", X_train, y_train, X_test, y_test, metadata={"attack": attack_info, "feature_norm": norm_info})


def load_superconductivity(cfg: dict[str, Any]) -> DatasetBundle:
    path = resolve_data_path(cfg.get("local_path", "data/superconductivty+data/train.csv"))
    df = pd.read_csv(path)
    if "critical_temp" not in df.columns:
        raise ValueError("Expected critical_temp column in Superconductivity data.")
    y = df["critical_temp"].to_numpy(dtype=np.float64)
    X = df.drop(columns=["critical_temp"]).to_numpy(dtype=np.float64)
    return _standardized_regression_bundle("superconductivity", X, y, cfg)


def _appliances_dataframe_to_X_y(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "Appliances" not in df.columns:
        raise ValueError("Expected Appliances column in Appliances Energy data.")
    df = df.copy()
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        hour = dt.dt.hour.fillna(0).to_numpy(dtype=np.float64) + dt.dt.minute.fillna(0).to_numpy(dtype=np.float64) / 60.0
        dow = dt.dt.dayofweek.fillna(0).to_numpy(dtype=np.float64)
        df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        df = df.drop(columns=["date"])
    y = df["Appliances"].to_numpy(dtype=np.float64)
    X = df.drop(columns=["Appliances"]).select_dtypes(include=["number"]).to_numpy(dtype=np.float64)
    return X, y


def load_appliances_energy(cfg: dict[str, Any]) -> DatasetBundle:
    path = resolve_data_path(cfg.get("local_path", "data/energydata_complete.csv"))
    df = pd.read_csv(path)
    X, y = _appliances_dataframe_to_X_y(df)
    return _standardized_regression_bundle("appliances_energy", X, y, cfg)


LOADERS = {
    "mnist_1v7": load_mnist_1v7,
    "letter_ij": load_letter_ij,
    "superconductivity": load_superconductivity,
    "appliances_energy": load_appliances_energy,
}


def load_dataset(cfg: dict[str, Any]) -> DatasetBundle:
    dataset_cfg = dict(cfg.get("dataset", {}))
    dataset_cfg.setdefault("seed", cfg.get("experiment", {}).get("seed", 0))
    name = dataset_cfg.get("name")
    if name not in LOADERS:
        raise ValueError(f"Unknown dataset: {name}. Available: {', '.join(sorted(LOADERS))}")
    return LOADERS[name](dataset_cfg)
