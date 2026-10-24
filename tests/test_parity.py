"""Recomputes the published scores from the saved model probabilities.

Runs when `TVAC_RUNS` points at the research run directory (v2/ and v2off/).
The research code pooled with a stale false-positive index (8, kiwi in the
17-class list); passing that index reproduces the originally reported
numbers, and the correct index gives the numbers now in docs/results.md.
"""

import json
import os
import pathlib

import numpy as np
import pandas as pd
import pytest

from tvac.evaluation import metrics
from tvac.fusion import fuse

RUNS = pathlib.Path(os.environ.get("TVAC_RUNS", "runs"))
CACO16 = list(metrics.CACOPHONY_RECALL)
LEGACY_FP_INDEX = 8

pytestmark = pytest.mark.skipif(
    not (RUNS / "v2" / "tracks.parquet").exists(),
    reason="saved predictions not found; set TVAC_RUNS",
)


def _published(run_dir: str, best: str, legacy: bool):
    tracks = pd.read_parquet(RUNS / "v2" / "tracks.parquet")
    starts = pd.read_parquet(RUNS / "v2" / "hdf_phys.parquet", columns=["t"])
    classes = json.loads((RUNS / "v2" / "classes.json").read_text())
    y = tracks["label"].map(classes.index).to_numpy()
    meta = tracks[["clip", "track", "site"]].assign(t=starts["t"].to_numpy())
    ftd = RUNS / run_dir / "ft"
    split = pd.read_parquet(ftd / "tracks.parquet")
    train_rows = split.loc[split["split"] == "train", "full_row"].to_numpy()
    val = np.load(ftd / f"{best}_val_probs.npz")
    val_rows = split["full_row"].to_numpy()[val["idx"]]
    test = np.load(ftd / f"{best}_test_probs.npz")
    pos = {r: i for i, r in enumerate(test["rows"])}
    physics = np.load(ftd / f"{best}_phys_probs.npz")
    prior = fuse.log_prior(y[train_rows], len(classes))
    fp = LEGACY_FP_INDEX if legacy else classes.index("false-positive")
    params = fuse.tune(
        y[val_rows],
        val["P"],
        physics["va"],
        meta.iloc[val_rows].reset_index(drop=True),
        prior,
        fp,
        trust_grid=(2.0,),
    )

    scored: list[int] = []

    def score(mask: np.ndarray, class_names: list[str] | None) -> float:
        rows = np.array([r for r in np.where(mask)[0] if r in pos])
        scored.append(len(rows))
        k = np.array([pos[r] for r in rows])
        pred = fuse.predict(
            params,
            test["P"][k],
            physics["te"][k],
            meta.iloc[rows].reset_index(drop=True),
            prior,
            fp,
        )
        cls = (
            [classes.index(c) for c in class_names]
            if class_names
            else np.unique(y[rows])
        )
        return 100 * metrics.mean_recall(y[rows], pred, classes=cls)

    return tracks, score, params, scored


@pytest.mark.parametrize(
    ("legacy", "tau", "caco", "ours"),
    [(True, 0.4, 76.8, 72.7), (False, 0.2, 77.2, 72.1)],
)
def test_v2_scores(legacy, tau, caco, ours):
    tracks, score, params, scored = _published("v2", "ft3", legacy)
    assert (params.w, params.clip_beta, params.visit_beta) == pytest.approx(
        (0.9, 1.0, 0.5)
    )
    assert params.tau == pytest.approx(tau)
    official = (tracks["official"] == "test").to_numpy()
    assert score(official, CACO16) == pytest.approx(caco, abs=0.05)
    wallaby_sites = set(tracks.loc[tracks["label"] == "wallaby", "site"])
    our_test = (tracks["test"] & ~tracks["site"].isin(wallaby_sites)).to_numpy()
    assert score(our_test, None) == pytest.approx(ours, abs=0.05)
    assert scored == [30117, 77891]


@pytest.mark.parametrize(("legacy", "visit_beta"), [(True, 0.5), (False, 1.0)])
def test_b_scores(legacy, visit_beta):
    tracks, score, params, scored = _published("v2off", "ft2", legacy)
    assert params.visit_beta == pytest.approx(visit_beta)
    assert params.tau == pytest.approx(0.1)
    official = (tracks["official"] == "test").to_numpy()
    assert score(official, CACO16) == pytest.approx(81.7, abs=0.05)
    assert scored == [30117]
