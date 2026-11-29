import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import torch

from tvac.data import classes
from tvac.features import physics
from tvac.models import augment
from tvac.models import head as head_lib
from tvac.models import train
from tvac.models import vjepa

SCRIPT_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts"
SPEC = importlib.util.spec_from_file_location(
    "make_figures_script", SCRIPT_PATH / "make_figures.py"
)
assert SPEC is not None and SPEC.loader is not None
make_figures = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(make_figures)


def test_make_figures_renders_plots_tables_and_showcase(tmp_path, monkeypatch):
    monkeypatch.setitem(vjepa.EMBED_DIMS, "tiny", 192)
    run = tmp_path / "v7_s0"
    base_dir = tmp_path / "v6"
    run.mkdir()
    base_dir.mkdir()

    n = 36
    rng = np.random.default_rng(7)
    labels = np.array([i % 3 for i in range(n)], dtype=int)
    pred_cur = labels.copy()
    pred_cur[0] = 1
    pred_base = labels.copy()
    pred_base[0:4] = 2

    rows = np.arange(n, dtype=np.int64)
    clips = np.arange(1000, 1000 + n, dtype=np.int64)
    units = np.array([10 + (i // 6) for i in range(n)], dtype=np.int64)
    sites = np.array([100 + (i // 6) for i in range(n)], dtype=np.int64)

    def _preds_df(pred: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "split": ["cacophony-heldout"] * n,
                "row": rows,
                "label": labels,
                "pred": pred,
                "site": sites,
                "clip": clips,
                "t": np.arange(n, dtype=float) * 60.0,
                "unit": units,
                "tuned_on": ["dev"] * n,
            }
        )

    _preds_df(pred_cur).to_parquet(run / "ft2_preds.parquet")
    _preds_df(pred_base).to_parquet(base_dir / "ft2_preds.parquet")

    phys_data = {
        c: np.zeros(n, dtype=np.float32) for c in physics.TOKEN_COLUMNS
    }
    phys_data["hdf_model_35"] = np.array(
        [1.0 if i < 20 else 0.0 for i in range(n)], dtype=np.float32
    )
    pd.DataFrame(phys_data).to_parquet(run / "physics.parquet")

    tracks_df = pd.DataFrame(
        {"clip": clips, "track": np.zeros(n, dtype=np.int64)}
    )
    tracks_df.to_parquet(run / "tracks.parquet")

    (run / "lp1.log").write_text("[lp1] step 50 loss 2.100\n")
    (run / "ft1.log").write_text(
        "[ft1] step 50 loss 1.500\n[ft1] step 100 loss 1.120\n"
    )

    res = 64
    pool = "foveated"
    n_tok = vjepa.n_cells(augment.N_FRAMES, res, pool)
    torch.manual_seed(0)
    enc = vjepa.build_encoder("tiny", trainable=False)
    head = head_lib.TokenHead(
        len(classes.CLASSES), n_tok, enc.embed_dim, n_physics=0
    )
    cfg = train.TrainConfig(res=res, pool=pool)
    state = train.make_state(enc, head, cfg, fine_tune=True)
    train.save(str(run / "ft2.pt"), enc, head, state)

    np.savez(
        run / "ft2_val_probs.npz",
        P=np.zeros((0, len(classes.CLASSES)), np.float32),
        rows=np.zeros(0, np.int64),
        val_rows=np.zeros(0, np.int64),
        pool=pool,
    )
    np.save(run / "matched.npy", np.ones(n, dtype=bool))
    crops = rng.integers(
        0, 256, (n, augment.N_FRAMES, 3, 48, 48), dtype=np.uint8
    )
    np.save(run / "crops.npy", crops)

    make_figures.main(
        [
            "--run",
            str(run),
            "--checkpoint",
            "ft2",
            "--split",
            "cacophony-heldout",
            "--baseline-preds",
            str(base_dir / "ft2_preds.parquet"),
            "--resamples",
            "20",
            "--device",
            "cpu",
        ]
    )

    figs = run / "figures"
    for name in (
        "scoreboard_precision_recall_f1.webp",
        "scoreboard_precision_recall_f1.png",
        "per_class_all.webp",
        "confusion_matrix.webp",
        "training_loss.webp",
        "metrics_breakdown.json",
        "summary_tables.md",
    ):
        assert (figs / name).is_file() and (figs / name).stat().st_size > 0

    breakdown = json.loads((figs / "metrics_breakdown.json").read_text())
    assert breakdown["split"] == "cacophony-heldout"
    assert "all" in breakdown["subsets"]
    assert "all" in breakdown["paired_deltas"]

    showcase = figs / "showcase"
    manifest = json.loads((showcase / "manifest.json").read_text())
    assert len(manifest) >= 1
    slug = manifest[0]["slug"]
    for suffix in (
        "_input.webp",
        "_input_still.webp",
        "_attn.webp",
        "_attn_still.webp",
        "_vsim.webp",
        "_vsim_still.webp",
    ):
        assert (showcase / f"{slug}{suffix}").stat().st_size > 0


def test_sensor_mask_prefers_hdf_radiometric(tmp_path):
    rows = np.array([0, 2])
    pd.DataFrame(
        {
            "hdf_radiometric": [1.0, 0.0, 1.0],
            "hdf_model_35": [0.0, 0.0, 0.0],
        }
    ).to_parquet(tmp_path / "physics.parquet")
    assert np.array_equal(
        make_figures._sensor_mask(tmp_path, rows), np.array([1.0, 1.0])
    )

    pd.DataFrame({"hdf_model_35": [0.0, 1.0, 0.0]}).to_parquet(
        tmp_path / "physics.parquet"
    )
    assert np.array_equal(
        make_figures._sensor_mask(tmp_path, rows), np.array([0.0, 0.0])
    )
