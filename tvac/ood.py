"""Zero-retraining Mahalanobis OOD ("unknown animal") detector.

Fits regularized class-conditional Gaussians `(means, shared_inv_cov)` on
in-distribution penultimate track embeddings (e.g. `student.forward_features`)
and flags unfamiliar species or sensor anomalies whose minimum Mahalanobis
distance `d_ood` exceeds a calibrated threshold (default: 95th percentile of
in-distribution training distances).
"""

from __future__ import annotations

import dataclasses
import os
import pathlib

import numpy as np


@dataclasses.dataclass(frozen=True)
class MahalanobisOOD:
    """Class-conditional Mahalanobis distance OOD scorer.

    Attributes:
        classes: Ordered tuple of class names corresponding to `means`.
        means: Class mean embeddings of shape `(C, D)` (float32).
        inv_cov: Shrunk shared precision matrix of shape `(D, D)` (float32).
        threshold: Recommended OOD alert threshold (e.g. 95th pct of ID).
        shrinkage: Diagonal shrinkage factor used during fitting.
    """

    classes: tuple[str, ...]
    means: np.ndarray
    inv_cov: np.ndarray
    threshold: float
    shrinkage: float = 0.1

    @classmethod
    def fit(
        cls,
        embeddings: np.ndarray,
        labels: np.ndarray,
        class_names: tuple[str, ...] | list[str],
        *,
        shrinkage: float = 0.1,
        quantile: float = 0.95,
    ) -> MahalanobisOOD:
        """Fits class means and a shrunk shared precision matrix.

        Args:
            embeddings: Penultimate embeddings `(N, D)`.
            labels: Integer class indices `(N,)` in `[0, len(class_names))`.
            class_names: Sequence of class names.
            shrinkage: Diagonal Ledoit-style regularization strength.
            quantile: In-distribution quantile for the default OOD threshold.

        Returns:
            Fitted `MahalanobisOOD` instance.

        Raises:
            ValueError: If no valid labelled embeddings are provided.
        """
        emb = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        if emb.ndim != 2 or len(emb) == 0:
            raise ValueError("embeddings must be a non-empty 2-D array")

        kept_names: list[str] = []
        means_list: list[np.ndarray] = []
        centered_list: list[np.ndarray] = []
        for cid, name in enumerate(class_names):
            mask = y == cid
            if not np.any(mask):
                continue
            mu = emb[mask].mean(axis=0)
            kept_names.append(str(name))
            means_list.append(mu)
            centered_list.append(emb[mask] - mu[None, :])

        if not means_list:
            raise ValueError("no embeddings matched any class index")

        means = np.stack(means_list, axis=0)
        centered = np.concatenate(centered_list, axis=0)
        dim = emb.shape[1]
        cov = (centered.T @ centered) / max(len(centered) - 1, 1)
        lam = float(shrinkage) * float(np.trace(cov)) / max(dim, 1)
        if lam <= 0.0:
            lam = 1e-4
        inv_cov = np.linalg.inv(cov + lam * np.eye(dim, dtype=np.float64))

        model = cls(
            classes=tuple(kept_names),
            means=means.astype(np.float32),
            inv_cov=inv_cov.astype(np.float32),
            threshold=0.0,
            shrinkage=float(shrinkage),
        )
        id_dists = model.score(emb)
        thresh = float(np.quantile(id_dists, quantile))
        return dataclasses.replace(model, threshold=thresh)

    def class_distances(self, embeddings: np.ndarray) -> np.ndarray:
        """Returns Mahalanobis distance `(N, C)` to every class centroid.

        Args:
            embeddings: Query embeddings `(N, D)` or `(D,)`.

        Returns:
            float32 array of shape `(N, C)`.
        """
        emb = np.asarray(embeddings, dtype=np.float64)
        if emb.ndim == 1:
            emb = emb[None, :]
        inv_c = self.inv_cov.astype(np.float64)
        out = np.empty((len(emb), len(self.means)), dtype=np.float32)
        for i, mu in enumerate(self.means.astype(np.float64)):
            diff = emb - mu[None, :]
            d2 = np.sum((diff @ inv_c) * diff, axis=1)
            out[:, i] = np.sqrt(np.maximum(d2, 0.0)).astype(np.float32)
        return out

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """Returns minimum Mahalanobis distance `d_ood` `(N,)` across classes.

        Args:
            embeddings: Query embeddings `(N, D)` or `(D,)`.

        Returns:
            float32 array of shape `(N,)`; higher values indicate OOD tracks.
        """
        return np.min(self.class_distances(embeddings), axis=1)

    def is_ood(
        self,
        embeddings: np.ndarray,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Returns boolean OOD flags `(N,)` where `d_ood > threshold`."""
        t = self.threshold if threshold is None else float(threshold)
        return self.score(embeddings) > t

    def save(self, path: str | os.PathLike[str]) -> pathlib.Path:
        """Saves compact `.npz` statistics (~50–200 KB)."""
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            classes=np.asarray(self.classes, dtype=str),
            means=self.means.astype(np.float32),
            inv_cov=self.inv_cov.astype(np.float32),
            threshold=np.asarray([self.threshold], dtype=np.float32),
            shrinkage=np.asarray([self.shrinkage], dtype=np.float32),
        )
        return out

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> MahalanobisOOD:
        """Loads a saved `.npz` Mahalanobis OOD statistics file."""
        with np.load(path, allow_pickle=False) as d:
            return cls(
                classes=tuple(str(c) for c in d["classes"].tolist()),
                means=d["means"].astype(np.float32),
                inv_cov=d["inv_cov"].astype(np.float32),
                threshold=float(d["threshold"][0]),
                shrinkage=float(d["shrinkage"][0]),
            )


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalizes rows of a 2-D float32 array."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


@dataclasses.dataclass(frozen=True)
class CosineKNNOOD:
    """L2-normalized k-NN OOD scorer (Sun et al., ICML 2022).

    Non-parametric complement to `MahalanobisOOD` that avoids single-Gaussian
    class assumptions (handling multimodal classes such as `bird`) and excels
    on near-OOD wildlife species.

    Attributes:
        bank: L2-normalized reference embeddings of shape `(N, D)` (float32).
        k: Number of nearest neighbors averaged for cosine distance.
        threshold: Recommended OOD alert threshold (e.g. 95th pct of ID).
    """

    bank: np.ndarray
    k: int
    threshold: float

    @classmethod
    def fit(
        cls,
        embeddings: np.ndarray,
        *,
        k: int = 10,
        quantile: float = 0.95,
    ) -> CosineKNNOOD:
        """Builds an L2-normalized reference bank and calibrates threshold.

        Args:
            embeddings: In-distribution penultimate embeddings `(N, D)`.
            k: Number of nearest neighbors (`1 <= k < N`).
            quantile: In-distribution quantile for the default OOD threshold.

        Returns:
            Fitted `CosineKNNOOD` instance.

        Raises:
            ValueError: If `embeddings` is empty or `k` is out of range.
        """
        bank = _l2_normalize(embeddings)
        if bank.ndim != 2 or len(bank) < 2:
            raise ValueError("embeddings must be a 2-D array with >= 2 rows")
        k_eff = min(int(k), len(bank) - 1)
        if k_eff < 1:
            raise ValueError("k must be >= 1")
        sims = bank @ bank.T
        np.fill_diagonal(sims, -2.0)
        topk = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
        id_dists = 1.0 - topk.mean(axis=1)
        thresh = float(np.quantile(id_dists, quantile))
        return cls(bank=bank.astype(np.float32), k=k_eff, threshold=thresh)

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """Returns mean cosine distance `(N,)` to the `k` nearest ID neighbors.

        Args:
            embeddings: Query embeddings `(N, D)` or `(D,)`.

        Returns:
            float32 array of shape `(N,)`; higher values indicate OOD tracks.
        """
        q = _l2_normalize(embeddings)
        sims = q @ self.bank.T
        k_eff = min(self.k, len(self.bank))
        topk = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
        return (1.0 - topk.mean(axis=1)).astype(np.float32)

    def is_ood(
        self,
        embeddings: np.ndarray,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Returns boolean OOD flags `(N,)` where `score > threshold`."""
        t = self.threshold if threshold is None else float(threshold)
        return self.score(embeddings) > t

    def save(self, path: str | os.PathLike[str]) -> pathlib.Path:
        """Saves compact `.npz` k-NN bank."""
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            bank=self.bank.astype(np.float32),
            k=np.asarray([self.k], dtype=np.int64),
            threshold=np.asarray([self.threshold], dtype=np.float32),
        )
        return out

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> CosineKNNOOD:
        """Loads a saved `.npz` cosine k-NN OOD bank."""
        with np.load(path, allow_pickle=False) as d:
            return cls(
                bank=d["bank"].astype(np.float32),
                k=int(d["k"][0]),
                threshold=float(d["threshold"][0]),
            )
