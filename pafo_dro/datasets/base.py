from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass
class DatasetBundle:
    name: str
    task: Literal["classification", "regression"]
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    y_train_raw: np.ndarray | None = None
    y_test_raw: np.ndarray | None = None
    target_mean: float | None = None
    target_std: float | None = None
    y_scaler: object | None = None
    feature_names: list[str] | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def n_train(self) -> int:
        return int(self.X_train.shape[0])

    @property
    def n_test(self) -> int:
        return int(self.X_test.shape[0])

    @property
    def d(self) -> int:
        return int(self.X_train.shape[1])
