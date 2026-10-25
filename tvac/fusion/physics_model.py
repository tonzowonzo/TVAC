"""LightGBM classifier on the hand-made physics features."""

import types
from collections.abc import Mapping
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

N_SEEDS = 3
PARAMS = types.MappingProxyType(
    dict(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight="balanced",
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
)
TUNED_PARAMS = types.MappingProxyType(
    {
        **PARAMS,
        "n_estimators": 1200,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 60,
    }
)


class PhysicsModel:
    """A seed ensemble of balanced LightGBM classifiers."""

    def __init__(
        self,
        n_seeds: int = N_SEEDS,
        n_jobs: int = 8,
        params: Mapping[str, Any] = PARAMS,
    ) -> None:
        """Initialises unfitted models with seeds 0 … n_seeds − 1.

        `params` defaults to the published settings; `TUNED_PARAMS` are
        smaller trees, more of them, at a lower learning rate.
        """
        self.models = [
            lgb.LGBMClassifier(random_state=s, n_jobs=n_jobs, **params)
            for s in range(n_seeds)
        ]

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> "PhysicsModel":
        """Fits every seed on the same data; NaN features are allowed."""
        for m in self.models:
            m.fit(features, labels)
        return self

    def predict_proba(
        self, features: pd.DataFrame, n_classes: int
    ) -> np.ndarray:
        """Mean class probabilities over seeds, one column per class index.

        Classes absent from training get probability 0.
        """
        out = np.zeros((len(features), n_classes))
        for m in self.models:
            out[:, m.classes_] += m.predict_proba(features)
        return out / len(self.models)
