"""LightGBM classifier on the hand-made physics features."""

import lightgbm as lgb
import numpy as np
import pandas as pd

N_SEEDS = 3
PARAMS = dict(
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


class PhysicsModel:
    """A seed ensemble of balanced LightGBM classifiers."""

    def __init__(self, n_seeds: int = N_SEEDS, n_jobs: int = 8) -> None:
        """Initialises unfitted models with seeds 0 … n_seeds − 1."""
        self.models = [
            lgb.LGBMClassifier(random_state=s, n_jobs=n_jobs, **PARAMS)
            for s in range(n_seeds)
        ]

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> "PhysicsModel":
        """Fits every seed on the same data; NaN features are allowed."""
        for m in self.models:
            m.fit(features, labels)
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Mean class probabilities over seeds."""
        return np.mean([m.predict_proba(features) for m in self.models], 0)
