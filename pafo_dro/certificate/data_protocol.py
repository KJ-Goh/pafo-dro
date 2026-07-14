from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pafo_dro.datasets.base import DatasetBundle
from pafo_dro.datasets.loading import resolve_data_path, _appliances_dataframe_to_X_y


@dataclass(frozen=True)
class SupportManifest:
    dimension: int
    lower: np.ndarray
    upper: np.ndarray
    norm: Literal["l2", "l1"]
    diameter: float
    feature_radius: float
    joint_radius: float | None
    transform_description: str
    metric_name: str = "l2"
    center: np.ndarray | None = None
    enclosing_radius: float | None = None
    label_values: tuple[float, ...] | None = None
    label_mismatch_cost: float | None = None

    def to_json_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["lower"] = self.lower.tolist()
        out["upper"] = self.upper.tolist()
        out["center"] = None if self.center is None else self.center.tolist()
        return out


@dataclass(frozen=True)
class DataProvenance:
    iid_certificate_sample: bool
    transform_independent_of_certificate: bool
    test_untouched: bool
    pilot_indices_hash: str
    certificate_indices_hash: str
    test_indices_hash: str
    split_description: str

    def assert_certificate_ready(self) -> None:
        if not self.iid_certificate_sample:
            raise ValueError("Certificate sample is not marked i.i.d.")
        if not self.transform_independent_of_certificate:
            raise ValueError("Transform is not independent of certificate sample.")
        if not self.test_untouched:
            raise ValueError("Test split is not marked untouched.")


@dataclass(frozen=True)
class PilotTransform:
    feature_lower: np.ndarray
    feature_upper: np.ndarray
    target_lower: float | None
    target_upper: float | None
    task: str
    description: str

    def transform_features(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        lo = self.feature_lower
        hi = self.feature_upper
        width = np.maximum(hi - lo, 1e-12)
        Xc = np.clip(X, lo, hi)
        return 2.0 * (Xc - lo) / width - 1.0

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if self.target_lower is None or self.target_upper is None:
            return y
        width = max(float(self.target_upper) - float(self.target_lower), 1e-12)
        yc = np.clip(y, float(self.target_lower), float(self.target_upper))
        return 2.0 * (yc - float(self.target_lower)) / width - 1.0

    def inverse_target(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if self.target_lower is None or self.target_upper is None:
            return y
        width = max(float(self.target_upper) - float(self.target_lower), 1e-12)
        return 0.5 * (y + 1.0) * width + float(self.target_lower)

    def support_manifest(self, d: int) -> SupportManifest:
        if self.description == "deterministic MNIST pixel scaling to [0,1]":
            lower = np.zeros(d, dtype=np.float64)
            upper = np.ones(d, dtype=np.float64)
            feature_radius = float(np.sqrt(d))
            joint_radius = None
        elif self.task == "regression":
            lower = np.full(d + 1, -1.0, dtype=np.float64)
            upper = np.full(d + 1, 1.0, dtype=np.float64)
            feature_radius = float(np.sqrt(d))
            joint_radius = float(np.sqrt(d + 1))
        else:
            lower = np.full(d, -1.0, dtype=np.float64)
            upper = np.full(d, 1.0, dtype=np.float64)
            feature_radius = float(np.sqrt(d))
            joint_radius = None
        center = 0.5 * (lower + upper)
        enclosing_radius = float(0.5 * np.linalg.norm(upper - lower))
        return SupportManifest(
            dimension=int(lower.size),
            lower=lower,
            upper=upper,
            norm="l2",
            diameter=float(np.linalg.norm(upper - lower)),
            feature_radius=feature_radius,
            joint_radius=joint_radius,
            transform_description=self.description,
            metric_name="l2",
            center=center,
            enclosing_radius=enclosing_radius,
            label_values=None if self.task == "regression" else (-1.0, 1.0),
            label_mismatch_cost=None,
        )


@dataclass(frozen=True)
class CertificateData:
    bundle: DatasetBundle
    pilot_indices: np.ndarray
    certificate_indices: np.ndarray
    test_indices: np.ndarray
    transform: PilotTransform
    support: SupportManifest
    provenance: DataProvenance


def _hash_indices(indices: np.ndarray) -> str:
    arr = np.asarray(indices, dtype=np.int64).reshape(-1)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _split_indices(n: int, pilot_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 < float(pilot_fraction) < 1.0):
        raise ValueError("pilot_fraction must lie in (0, 1).")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_pilot = max(1, int(round(float(pilot_fraction) * n)))
    if n_pilot >= n:
        raise ValueError("pilot split leaves no certificate observations.")
    return np.sort(perm[:n_pilot]), np.sort(perm[n_pilot:])


def _fit_box_transform(X_pilot: np.ndarray, y_pilot: np.ndarray | None, task: str, clip_quantile: float) -> PilotTransform:
    if not (0.0 <= float(clip_quantile) < 0.5):
        raise ValueError("clip_quantile must lie in [0, 0.5).")
    q = float(clip_quantile)
    if q == 0.0:
        flo = np.min(X_pilot, axis=0)
        fhi = np.max(X_pilot, axis=0)
    else:
        flo = np.quantile(X_pilot, q, axis=0)
        fhi = np.quantile(X_pilot, 1.0 - q, axis=0)
    same = fhi <= flo
    fhi = fhi.copy()
    flo = flo.copy()
    fhi[same] = flo[same] + 1.0
    if task == "regression":
        if y_pilot is None:
            raise ValueError("Regression pilot transform requires pilot targets.")
        if q == 0.0:
            tlo = float(np.min(y_pilot))
            thi = float(np.max(y_pilot))
        else:
            tlo = float(np.quantile(y_pilot, q))
            thi = float(np.quantile(y_pilot, 1.0 - q))
        if thi <= tlo:
            thi = tlo + 1.0
    else:
        tlo = None
        thi = None
    return PilotTransform(
        feature_lower=np.asarray(flo, dtype=np.float64),
        feature_upper=np.asarray(fhi, dtype=np.float64),
        target_lower=tlo,
        target_upper=thi,
        task=task,
        description=f"pilot-fitted clipping q={q:g} and affine scaling to [-1,1]",
    )


def _load_raw_regression(name: str, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if name == "superconductivity":
        path = resolve_data_path(cfg.get("local_path", "data/superconductivty+data/train.csv"))
        df = pd.read_csv(path)
        return df.drop(columns=["critical_temp"]).to_numpy(dtype=np.float64), df["critical_temp"].to_numpy(dtype=np.float64)
    if name == "appliances_energy":
        path = resolve_data_path(cfg.get("local_path", "data/energydata_complete.csv"))
        df = pd.read_csv(path)
        return _appliances_dataframe_to_X_y(df)
    raise ValueError(f"Certificate raw regression loader does not support {name!r}.")


def _load_raw_classification(name: str, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if name == "mnist_1v7":
        path = resolve_data_path(cfg.get("local_path", "data/processed/mnist_1v7/mnist_1v7.npz"))
        data = np.load(path)
        X_train = data["X_train"].astype(np.float64) / 255.0
        X_test = data["X_test"].astype(np.float64) / 255.0
        y_train = data["y_train"].astype(np.float64)
        y_test = data["y_test"].astype(np.float64)
        return X_train, y_train, X_test, y_test, np.arange(X_train.shape[0]), np.arange(X_test.shape[0])
    if name == "letter_ij":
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
        y_train = np.where(labels_all[train_idx] == positive, 1.0, -1.0).astype(np.float64)
        y_test = np.where(labels_all[test_idx] == positive, 1.0, -1.0).astype(np.float64)
        return X_all[train_idx], y_train, X_all[test_idx], y_test, train_idx, test_idx
    raise ValueError(f"Certificate raw classification loader does not support {name!r}.")


def load_clean_certificate_regression_data(cfg: dict[str, Any]) -> CertificateData:
    dataset_cfg = dict(cfg.get("dataset", {}) or {})
    if (dataset_cfg.get("attack", {}) or {}).get("mode", "clean") != "clean":
        raise ValueError("clean_certificate track rejects attacked dataset configs.")
    cert_cfg = dict(cfg.get("certificate_track", {}) or {})
    seed = int(cfg.get("experiment", {}).get("seed", 0))
    name = str(dataset_cfg["name"])
    X, y = _load_raw_regression(name, dataset_cfg)
    max_samples = dataset_cfg.get("max_samples")
    if max_samples is not None and int(max_samples) < X.shape[0]:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(X.shape[0], size=int(max_samples), replace=False))
        X = X[keep]
        y = y[keep]
    all_idx = np.arange(X.shape[0])
    train_idx, test_idx = train_test_split(all_idx, test_size=dataset_cfg.get("test_size", 0.2), random_state=seed)
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)
    pilot_rel, cert_rel = _split_indices(train_idx.size, float(cert_cfg.get("pilot_fraction", 0.1)), seed + 7919)
    pilot_idx = train_idx[pilot_rel]
    cert_idx = train_idx[cert_rel]
    transform = _fit_box_transform(
        X[pilot_idx],
        y[pilot_idx],
        "regression",
        float(cert_cfg.get("clip_quantile", 0.0)),
    )
    X_cert = transform.transform_features(X[cert_idx])
    y_cert = transform.transform_target(y[cert_idx])
    X_test = transform.transform_features(X[test_idx])
    y_test = transform.transform_target(y[test_idx])
    support = transform.support_manifest(X_cert.shape[1])
    provenance = DataProvenance(
        iid_certificate_sample=True,
        transform_independent_of_certificate=True,
        test_untouched=True,
        pilot_indices_hash=_hash_indices(pilot_idx),
        certificate_indices_hash=_hash_indices(cert_idx),
        test_indices_hash=_hash_indices(test_idx),
        split_description="original data split into train/test, then train split into pilot/certificate before fitting transform",
    )
    provenance.assert_certificate_ready()
    bundle = DatasetBundle(
        name=name,
        task="regression",
        X_train=X_cert,
        y_train=y_cert,
        X_test=X_test,
        y_test=y_test,
        y_train_raw=y[cert_idx],
        y_test_raw=y[test_idx],
        target_mean=None,
        target_std=None,
        y_scaler=None,
        metadata={"track": "clean_certificate", "provenance": provenance, "support": support},
    )
    return CertificateData(
        bundle=bundle,
        pilot_indices=pilot_idx,
        certificate_indices=cert_idx,
        test_indices=test_idx,
        transform=transform,
        support=support,
        provenance=provenance,
    )


def load_clean_certificate_classification_data(cfg: dict[str, Any]) -> CertificateData:
    dataset_cfg = dict(cfg.get("dataset", {}) or {})
    if (dataset_cfg.get("attack", {}) or {}).get("mode", "clean") != "clean":
        raise ValueError("clean_certificate track rejects attacked dataset configs.")
    cert_cfg = dict(cfg.get("certificate_track", {}) or {})
    seed = int(cfg.get("experiment", {}).get("seed", 0))
    name = str(dataset_cfg["name"])
    X_train_raw, y_train_raw, X_test_raw, y_test, source_train_idx, source_test_idx = _load_raw_classification(name, dataset_cfg)
    max_samples = dataset_cfg.get("max_samples")
    if max_samples is not None and int(max_samples) < X_train_raw.shape[0]:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(X_train_raw.shape[0], size=int(max_samples), replace=False))
        X_train_raw = X_train_raw[keep]
        y_train_raw = y_train_raw[keep]
        source_train_idx = source_train_idx[keep]
    pilot_rel, cert_rel = _split_indices(X_train_raw.shape[0], float(cert_cfg.get("pilot_fraction", 0.1)), seed + 7919)
    if name == "mnist_1v7":
        transform = PilotTransform(
            feature_lower=np.zeros(X_train_raw.shape[1], dtype=np.float64),
            feature_upper=np.ones(X_train_raw.shape[1], dtype=np.float64),
            target_lower=None,
            target_upper=None,
            task="classification",
            description="deterministic MNIST pixel scaling to [0,1]",
        )
        X_cert = X_train_raw[cert_rel]
        X_test = X_test_raw
    else:
        transform = _fit_box_transform(
            X_train_raw[pilot_rel],
            None,
            "classification",
            float(cert_cfg.get("clip_quantile", 0.0)),
        )
        X_cert = transform.transform_features(X_train_raw[cert_rel])
        X_test = transform.transform_features(X_test_raw)
    y_cert = y_train_raw[cert_rel]
    support = transform.support_manifest(X_cert.shape[1])
    pilot_idx = source_train_idx[pilot_rel]
    cert_idx = source_train_idx[cert_rel]
    provenance = DataProvenance(
        iid_certificate_sample=True,
        transform_independent_of_certificate=True,
        test_untouched=True,
        pilot_indices_hash=_hash_indices(pilot_idx),
        certificate_indices_hash=_hash_indices(cert_idx),
        test_indices_hash=_hash_indices(source_test_idx),
        split_description="official clean train/test split retained, then training split into pilot/certificate before fitting transform",
    )
    provenance.assert_certificate_ready()
    bundle = DatasetBundle(
        name=name,
        task="classification",
        X_train=np.asarray(X_cert, dtype=np.float64),
        y_train=np.asarray(y_cert, dtype=np.float64),
        X_test=np.asarray(X_test, dtype=np.float64),
        y_test=np.asarray(y_test, dtype=np.float64),
        metadata={"track": "clean_certificate", "provenance": provenance, "support": support},
    )
    return CertificateData(
        bundle=bundle,
        pilot_indices=pilot_idx,
        certificate_indices=cert_idx,
        test_indices=source_test_idx,
        transform=transform,
        support=support,
        provenance=provenance,
    )
