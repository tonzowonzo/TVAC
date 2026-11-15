import numpy as np

from tvac.data import classes
from tvac.evaluation import protocol

BIRD = classes.CLASSES.index("bird")
CAT = classes.CLASSES.index("cat")
FP, INSECT = protocol.FALSE_POSITIVE, protocol.INSECT


def test_cacophony_splits_fold_insect_calls_and_average_16_classes():
    labels = np.array([BIRD, FP, -1, INSECT])
    pred = np.array([INSECT, INSECT, BIRD, INSECT])
    for split in ("cacophony", "cacophony-dev", "cacophony-heldout"):
        yt, pt, cls, keep = protocol.scored_calls(labels, pred, split)
        assert keep.tolist() == [True, True, False, True]
        assert yt.tolist() == [BIRD, FP, INSECT]
        assert pt.tolist() == [FP, FP, FP]
        assert len(cls) == 16 and INSECT not in cls
        ys, ps = protocol.without_insect_tracks(yt, pt, split)
        assert ys.tolist() == [BIRD, FP] and ps.tolist() == [FP, FP]
    assert pred.tolist() == [INSECT, INSECT, BIRD, INSECT]


def test_other_splits_score_the_classes_present_as_called():
    labels = np.array([CAT, INSECT, -1, CAT])
    pred = np.array([INSECT, INSECT, CAT, CAT])
    yt, pt, cls, keep = protocol.scored_calls(labels, pred, "ours")
    assert yt.tolist() == [CAT, INSECT, CAT]
    assert pt.tolist() == [INSECT, INSECT, CAT]
    assert cls == sorted([CAT, INSECT])
    ys, ps = protocol.without_insect_tracks(yt, pt, "ours")
    assert ys is yt and ps is pt
