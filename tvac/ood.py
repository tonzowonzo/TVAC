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


def _prep_physics(
    physics: np.ndarray,
    median: np.ndarray | None = None,
    iqr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Applies signed-log + robust median/IQR scaling to raw physics."""
    clean = np.nan_to_num(
        np.asarray(physics, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if clean.ndim == 1:
        clean = clean[None, :]
    x = np.sign(clean) * np.log1p(np.abs(clean))
    if median is None or iqr is None:
        median = np.median(x, axis=0)
        q75 = np.percentile(x, 75, axis=0)
        q25 = np.percentile(x, 25, axis=0)
        iqr = np.maximum(q75 - q25, 1e-3)
    scaled = np.clip((x - median) / iqr, -10.0, 10.0).astype(np.float32)
    return scaled, median.astype(np.float32), iqr.astype(np.float32)


@dataclasses.dataclass(frozen=True)
class CosineKNNOOD:
    """L2-normalized k-NN OOD scorer (Sun et al., ICML 2022).

    Non-parametric complement to `MahalanobisOOD` that avoids single-Gaussian
    class assumptions (handling multimodal classes such as `bird`) and excels
    on near-OOD wildlife species. Optionally concatenates robust-scaled raw
    physics features (`[l2(emb), physics_weight * l2(physics)]`) so scale and
    motion anomalies that 48x48 crop resizing erases are caught jointly.

    Attributes:
        bank: L2-normalized reference embeddings of shape `(N, D)` (float32).
        k: Number of nearest neighbors averaged for cosine distance.
        threshold: Recommended OOD alert threshold (e.g. 95th pct of ID).
        physics_weight: Relative weight for optional raw physics features.
        phys_median: Fitted median of signed-log physics (or `None`).
        phys_iqr: Fitted IQR of signed-log physics (or `None`).
    """

    bank: np.ndarray
    k: int
    threshold: float
    physics_weight: float = 0.0
    phys_median: np.ndarray | None = None
    phys_iqr: np.ndarray | None = None

    @classmethod
    def fit(
        cls,
        embeddings: np.ndarray,
        *,
        physics: np.ndarray | None = None,
        physics_weight: float = 0.25,
        k: int = 10,
        quantile: float = 0.95,
    ) -> CosineKNNOOD:
        """Builds an L2-normalized reference bank and calibrates threshold.

        Args:
            embeddings: In-distribution penultimate embeddings `(N, D)`.
            physics: Optional raw physics features `(N, P)` fused jointly with
                `embeddings` as `[l2(emb), physics_weight * l2(physics)]`.
            physics_weight: Weight `alpha` applied to L2-normalized physics.
            k: Number of nearest neighbors (`1 <= k < N`).
            quantile: In-distribution quantile for the default OOD threshold.

        Returns:
            Fitted `CosineKNNOOD` instance.

        Raises:
            ValueError: If `embeddings` is empty or `k` is out of range.
        """
        emb = _l2_normalize(embeddings)
        if emb.ndim != 2 or len(emb) < 2:
            raise ValueError("embeddings must be a 2-D array with >= 2 rows")
        k_eff = min(int(k), len(emb) - 1)
        if k_eff < 1:
            raise ValueError("k must be >= 1")

        p_weight = 0.0
        p_med: np.ndarray | None = None
        p_iqr: np.ndarray | None = None
        if physics is not None and physics_weight > 0.0:
            p_scaled, p_med, p_iqr = _prep_physics(physics)
            if len(p_scaled) != len(emb):
                raise ValueError("physics row count must match embeddings")
            p_weight = float(physics_weight)
            joint = np.concatenate(
                [emb, p_weight * _l2_normalize(p_scaled)], axis=1
            )
            bank = _l2_normalize(joint)
        else:
            bank = emb

        sims = bank @ bank.T
        np.fill_diagonal(sims, -2.0)
        topk = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
        id_dists = 1.0 - topk.mean(axis=1)
        thresh = float(np.quantile(id_dists, quantile))
        return cls(
            bank=bank.astype(np.float32),
            k=k_eff,
            threshold=thresh,
            physics_weight=p_weight,
            phys_median=p_med,
            phys_iqr=p_iqr,
        )

    def _encode_query(
        self,
        embeddings: np.ndarray,
        physics: np.ndarray | None = None,
    ) -> np.ndarray:
        """L2-normalizes query embeddings (and optional physics)."""
        emb = _l2_normalize(embeddings)
        if self.physics_weight > 0.0 and self.phys_median is not None:
            if physics is None:
                raise ValueError(
                    "physics must be provided when CosineKNNOOD was fitted "
                    "with physics features"
                )
            p_scaled, _, _ = _prep_physics(
                physics, self.phys_median, self.phys_iqr
            )
            joint = np.concatenate(
                [emb, self.physics_weight * _l2_normalize(p_scaled)], axis=1
            )
            return _l2_normalize(joint)
        return emb

    def score(
        self,
        embeddings: np.ndarray,
        physics: np.ndarray | None = None,
    ) -> np.ndarray:
        """Returns mean cosine distance `(N,)` to the `k` nearest ID neighbors.

        Args:
            embeddings: Query embeddings `(N, D)` or `(D,)`.
            physics: Optional raw physics `(N, P)` or `(P,)` when fitted with
                joint physics.

        Returns:
            float32 array of shape `(N,)`; higher values indicate OOD tracks.
        """
        q = self._encode_query(embeddings, physics)
        sims = q @ self.bank.T
        k_eff = min(self.k, len(self.bank))
        topk = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
        return (1.0 - topk.mean(axis=1)).astype(np.float32)

    def is_ood(
        self,
        embeddings: np.ndarray,
        physics: np.ndarray | None = None,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Returns boolean OOD flags `(N,)` where `score > threshold`."""
        t = self.threshold if threshold is None else float(threshold)
        return self.score(embeddings, physics=physics) > t

    def save(self, path: str | os.PathLike[str]) -> pathlib.Path:
        """Saves compact `.npz` k-NN bank."""
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if self.phys_median is not None and self.phys_iqr is not None:
            np.savez_compressed(
                out,
                bank=self.bank.astype(np.float32),
                k=np.asarray([self.k], dtype=np.int64),
                threshold=np.asarray([self.threshold], dtype=np.float32),
                physics_weight=np.asarray(
                    [self.physics_weight], dtype=np.float32
                ),
                phys_median=self.phys_median.astype(np.float32),
                phys_iqr=self.phys_iqr.astype(np.float32),
            )
        else:
            np.savez_compressed(
                out,
                bank=self.bank.astype(np.float32),
                k=np.asarray([self.k], dtype=np.int64),
                threshold=np.asarray([self.threshold], dtype=np.float32),
                physics_weight=np.asarray(
                    [self.physics_weight], dtype=np.float32
                ),
            )
        return out

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> CosineKNNOOD:
        """Loads a saved `.npz` cosine k-NN OOD bank."""
        with np.load(path, allow_pickle=False) as d:
            p_weight = (
                float(d["physics_weight"][0]) if "physics_weight" in d else 0.0
            )
            p_med = (
                d["phys_median"].astype(np.float32)
                if "phys_median" in d
                else None
            )
            p_iqr = (
                d["phys_iqr"].astype(np.float32) if "phys_iqr" in d else None
            )
            return cls(
                bank=d["bank"].astype(np.float32),
                k=int(d["k"][0]),
                threshold=float(d["threshold"][0]),
                physics_weight=p_weight,
                phys_median=p_med,
                phys_iqr=p_iqr,
            )


@dataclasses.dataclass(frozen=True)
class PhysicsScaleOOD:
    """Dedicated raw-scale physics-only OOD branch (v9 Pillar 3).

    48x48 crop resizing erases absolute animal scale (`kangaroo` vs `wallaby`,
    `cow` vs `sheep`, `horse`, `sealion`). Fitting a separate shrunk
    class-conditional Mahalanobis model on signed-log robust-scaled raw
    physics features catches scale, thermal-mass, and gait-speed anomalies
    independently of the visual backbone.

    Attributes:
        maha: Fitted `MahalanobisOOD` over robust-scaled physics vectors.
        phys_median: Fitted median of signed-log physics `(P,)` (float32).
        phys_iqr: Fitted IQR of signed-log physics `(P,)` (float32).
    """

    maha: MahalanobisOOD
    phys_median: np.ndarray
    phys_iqr: np.ndarray

    @property
    def threshold(self) -> float:
        """Returns the calibrated in-distribution OOD threshold."""
        return self.maha.threshold

    @classmethod
    def fit(
        cls,
        physics: np.ndarray,
        labels: np.ndarray,
        class_names: tuple[str, ...] | list[str],
        *,
        shrinkage: float = 0.1,
        quantile: float = 0.95,
    ) -> PhysicsScaleOOD:
        """Fits the physics-only Mahalanobis OOD branch on raw physics."""
        p_scaled, p_med, p_iqr = _prep_physics(physics)
        maha = MahalanobisOOD.fit(
            p_scaled,
            labels,
            class_names,
            shrinkage=shrinkage,
            quantile=quantile,
        )
        return cls(maha=maha, phys_median=p_med, phys_iqr=p_iqr)

    def score(self, physics: np.ndarray) -> np.ndarray:
        """Returns minimum Mahalanobis distance `(N,)` in raw physics space."""
        p_scaled, _, _ = _prep_physics(physics, self.phys_median, self.phys_iqr)
        return self.maha.score(p_scaled)

    def is_ood(
        self,
        physics: np.ndarray,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Returns boolean OOD flags `(N,)` where `score > threshold`."""
        t = self.threshold if threshold is None else float(threshold)
        return self.score(physics) > t

    def save(self, path: str | os.PathLike[str]) -> pathlib.Path:
        """Saves compact `.npz` physics-OOD statistics."""
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            classes=np.asarray(self.maha.classes, dtype=str),
            means=self.maha.means.astype(np.float32),
            inv_cov=self.maha.inv_cov.astype(np.float32),
            threshold=np.asarray([self.maha.threshold], dtype=np.float32),
            shrinkage=np.asarray([self.maha.shrinkage], dtype=np.float32),
            phys_median=self.phys_median.astype(np.float32),
            phys_iqr=self.phys_iqr.astype(np.float32),
        )
        return out

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> PhysicsScaleOOD:
        """Loads a saved `.npz` physics-OOD file."""
        with np.load(path, allow_pickle=False) as d:
            maha = MahalanobisOOD(
                classes=tuple(str(c) for c in d["classes"].tolist()),
                means=d["means"].astype(np.float32),
                inv_cov=d["inv_cov"].astype(np.float32),
                threshold=float(d["threshold"][0]),
                shrinkage=float(d["shrinkage"][0]),
            )
            return cls(
                maha=maha,
                phys_median=d["phys_median"].astype(np.float32),
                phys_iqr=d["phys_iqr"].astype(np.float32),
            )


def combine_ood_scores(
    visual_scores: np.ndarray,
    physics_scores: np.ndarray,
    *,
    visual_scale: tuple[float, float],
    physics_scale: tuple[float, float],
    physics_weight: float = 0.35,
) -> np.ndarray:
    """Fuses standardized visual and physics-only OOD scores.

    Args:
        visual_scores: Raw visual OOD scores `(N,)`.
        physics_scores: Raw physics-only OOD scores `(N,)`.
        visual_scale: `(median, iqr)` of in-distribution visual OOD scores.
        physics_scale: `(median, iqr)` of in-distribution physics OOD scores.
        physics_weight: Blend weight `w in [0, 1]` on standardized physics OOD.

    Returns:
        float32 fused OOD score `(N,)` (higher = more OOD).
    """
    v_med, v_iqr = visual_scale
    p_med, p_iqr = physics_scale
    z_vis = (np.asarray(visual_scores, dtype=np.float64) - v_med) / max(
        v_iqr, 1e-6
    )
    z_phys = (np.asarray(physics_scores, dtype=np.float64) - p_med) / max(
        p_iqr, 1e-6
    )
    w = float(np.clip(physics_weight, 0.0, 1.0))
    return ((1.0 - w) * z_vis + w * z_phys).astype(np.float32)


@dataclasses.dataclass(frozen=True)
class BiosecurityAlert:
    """Structured region-aware biosecurity alert for a single track.

    Attributes:
        pred_class: Top predicted in-distribution species name.
        pred_prob: Top predicted class probability.
        ood_score: Global OOD score (or visit-pooled OOD score).
        is_novel_ood: True if `ood_score > ood_threshold`.
        is_local_incursion: True if `pred_class` is outside `expected_species`
            with probability `>= incursion_threshold`.
        alert_type: One of `"none"`, `"novel_species_ood"`,
            `"local_incursion"`, or `"both"`.
    """

    pred_class: str
    pred_prob: float
    ood_score: float
    is_novel_ood: bool
    is_local_incursion: bool
    alert_type: str


@dataclasses.dataclass(frozen=True)
class BiosecurityMonitor:
    """Region-aware biosecurity monitor (v9 Pillar 3).

    Combines global OOD distance (catching globally novel species such as
    `wombat`, `fox`, `sealion`) with a site-specific `expected_species` allow
    list (catching locally unexpected incursions such as `stoat` or `rodent`
    on a predator-free sanctuary island).

    Attributes:
        class_names: Ordered tuple of model class names.
        expected_species: Frozenset of species normally present at this site.
        ood_threshold: Global OOD alert threshold.
        incursion_threshold: Minimum predicted probability to fire a local
            incursion alert for an unexpected known species.
        ignore_classes: Classes that never trigger local incursion alerts
            (default: `("false-positive", "insect")`).
    """

    class_names: tuple[str, ...]
    expected_species: frozenset[str]
    ood_threshold: float
    incursion_threshold: float = 0.50
    ignore_classes: frozenset[str] = frozenset({"false-positive", "insect"})

    def evaluate(
        self,
        probs: np.ndarray,
        ood_scores: np.ndarray,
    ) -> list[BiosecurityAlert]:
        """Evaluates per-track probabilities and OOD scores for alerts.

        Args:
            probs: Predicted class probabilities `(N, C)` or `(C,)`.
            ood_scores: Global (or visit-pooled) OOD scores `(N,)` or scalar.

        Returns:
            List of `BiosecurityAlert` records aligned with input tracks.
        """
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim == 1:
            p = p[None, :]
        sc = np.atleast_1d(np.asarray(ood_scores, dtype=np.float64))
        alerts: list[BiosecurityAlert] = []
        for i in range(len(p)):
            cid = int(np.argmax(p[i]))
            cname = self.class_names[cid]
            cprob = float(p[i, cid])
            d_ood = float(sc[i])
            novel = d_ood > self.ood_threshold
            incursion = (
                cname not in self.expected_species
                and cname not in self.ignore_classes
                and cprob >= self.incursion_threshold
            )
            if novel and incursion:
                kind = "both"
            elif novel:
                kind = "novel_species_ood"
            elif incursion:
                kind = "local_incursion"
            else:
                kind = "none"
            alerts.append(
                BiosecurityAlert(
                    pred_class=cname,
                    pred_prob=cprob,
                    ood_score=d_ood,
                    is_novel_ood=novel,
                    is_local_incursion=incursion,
                    alert_type=kind,
                )
            )
        return alerts
