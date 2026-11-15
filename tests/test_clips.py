import pathlib

import numpy as np
import pytest

from tvac.data import classes
from tvac.data import metadata
from tvac.data import splits
from tvac.evaluation import clips
from tvac.evaluation import protocol

BIRD = classes.CLASSES.index("bird")
CAT = classes.CLASSES.index("cat")
KIWI = classes.CLASSES.index("kiwi")
FP, INSECT = protocol.FALSE_POSITIVE, protocol.INSECT
N = len(classes.CLASSES)
TAGS = pathlib.Path(__file__).parent.parent / "labels" / "hdf5_tags.csv.gz"


def test_a_visit_chains_a_cameras_clips_by_their_starts():
    units = np.array([5, 5, 5, 5, 5, -1, -1, 5])
    clip = np.array([10, 10, 11, 12, 13, 14, 15, 9])
    start = np.array([0, 0, 500, 1100, 1801, 500, 900, 1200.0])
    visit = clips.visit_ids(units, clip, start)
    # Camera -1 sorts first. Clip 9 starts 100 s after clip 12, and clip
    # 13 more than ten minutes after clip 9.
    assert visit.tolist() == [1, 1, 1, 1, 2, 0, 0, 1]
    assert visit.dtype == np.int64
    assert clips.visit_ids(units, clip, start, gap_s=450).tolist() == [
        1,
        1,
        2,
        3,
        4,
        0,
        0,
        3,
    ]


def test_a_clip_without_a_start_time_is_its_own_visit():
    units = np.zeros(4, int)
    clip = np.array([1, 2, 3, 4])
    start = np.array([0.0, np.nan, 10.0, np.nan])
    visit = clips.visit_ids(units, clip, start)
    assert len(set(visit.tolist())) == 3
    assert visit[0] == visit[2]
    none = clips.visit_ids(units, clip, np.full(4, np.nan))
    assert len(set(none.tolist())) == 4


def test_set_scores_by_hand():
    groups = np.array([1, 1, 2, 3, 3, 4, 5])
    labels = np.array([BIRD, CAT, BIRD, FP, INSECT, CAT, FP])
    pred = np.array([BIRD, BIRD, CAT, FP, FP, CAT, KIWI])
    s = clips.set_scores(groups, labels, pred, N, [FP, INSECT])
    # bird: in groups 1, 2; called in 1.  cat: in 1, 4; called in 2, 4.
    # kiwi is called once but never occurs, so it is left out of the means.
    assert s["recall"] == pytest.approx(100 * (1 / 2 + 1 / 2) / 2)
    assert s["precision"] == pytest.approx(100 * (1 / 1 + 1 / 2) / 2)
    assert s["f1"] == pytest.approx(100 * (2 / 3 + 1 / 2) / 2)
    assert (s["groups"], s["empty"]) == (5, 2)
    assert s["empty_reported_empty"] == pytest.approx(50.0)
    assert s["exactly_right"] == pytest.approx(100 * 2 / 5)


def test_a_class_never_called_has_precision_0_and_ignored_calls_are_dropped():
    groups = np.array([1, 2])
    labels = np.array([BIRD, BIRD])
    s = clips.set_scores(
        groups, labels, np.array([FP, INSECT]), N, [FP, INSECT]
    )
    assert (s["recall"], s["precision"], s["f1"]) == (0.0, 0.0, 0.0)
    assert np.isnan(s["empty_reported_empty"]) and s["exactly_right"] == 0.0
    empty = clips.set_scores(groups, np.array([FP, FP]), labels, N, [FP])
    assert np.isnan(empty["recall"]) and empty["empty_reported_empty"] == 0.0
    nothing = clips.set_scores(groups[:0], labels[:0], labels[:0], N, [FP])
    assert nothing["groups"] == 0 and np.isnan(nothing["exactly_right"])


def test_set_scores_refuses_labels_and_calls_that_are_not_classes():
    groups = np.array([1, 2])
    good = np.array([BIRD, CAT])
    for bad in (np.array([BIRD, -1]), np.array([BIRD, N])):
        with pytest.raises(ValueError, match="labels outside"):
            clips.set_scores(groups, bad, good, N, [FP])
        with pytest.raises(ValueError, match="calls outside"):
            clips.set_scores(groups, good, bad, N, [FP])


def test_official_test_split_has_the_published_clips(track_table):
    labels = metadata.label_indices(
        track_table.assign(
            label_hdf5=metadata.read_tag_file(TAGS, track_table)
        ),
        "hdf5",
    )
    official = splits.test_rows(track_table, "official")
    assert len(official) == 30118
    rows = official[labels[official] >= 0]
    s = clips.set_scores(
        track_table["clip"].to_numpy()[rows],
        labels[rows],
        labels[rows],
        N,
        [FP, INSECT],
    )
    # docs/results.md: 20,021 clips, 2,423 of them empty; one more clip here
    # has a labelled track that gets no inference crop.
    assert (s["groups"], s["empty"]) == (20022, 2423)
    assert s["exactly_right"] == 100.0
