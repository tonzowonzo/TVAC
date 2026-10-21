import numpy as np
import pytest
from labels_scene import scene

from tvac.labels import transfer


def _old(regions, labels):
    return [
        transfer.LabelledTrack(i, r, lab)
        for i, (r, lab) in enumerate(zip(regions, labels, strict=True))
    ]


@pytest.fixture
def two_animals():
    possum = [(f, 30 + f, 40, 5.0) for f in range(20)]
    rat = [(f, 120 - f, 90, 4.0) for f in range(20)]
    th, regions = scene(30, [possum, rat])
    return th, regions, _old(regions, ["possum", "rodent"])


def test_identity_keeps_every_label(two_animals):
    th, regions, old = two_animals
    out = transfer.transfer(regions, old, {"possum", "rodent"}, th)
    assert [t.label for t in out] == ["possum", "rodent"]
    assert {t.rule for t in out} == {"animal"}


def test_fragments_keep_their_species(two_animals):
    th, regions, old = two_animals
    halves = [regions[0][:10], regions[0][10:]]
    assert [t.label for t in transfer.transfer(halves, old, set(), th)] == [
        "possum",
        "possum",
    ]


def test_cold_empty_tail_is_not_an_animal(two_animals):
    th, regions, old = two_animals
    last = regions[0][-1]
    tail = np.array([[*last[:4], f, 36, 0] for f in range(20, 30)])
    (t,) = transfer.transfer([tail], old, {"possum", "rodent"}, th)
    assert t.label == transfer.EXCLUDED
    assert t.rule == "unmatched"


@pytest.mark.parametrize(
    ("heat", "animals", "label", "rule"),
    [
        (4.0, {"possum"}, "possum", "clip-animal"),
        (0.3, {"possum"}, "false-positive", "fp"),
        (4.0, set(), "false-positive", "fp"),
        (4.0, {"possum", "cat"}, transfer.EXCLUDED, "fp-but-hot"),
    ],
)
def test_false_positive_tracks(heat, animals, label, rule):
    th, regions = scene(20, [[(f, 50, 50, heat) for f in range(15)]])
    (t,) = transfer.transfer(
        regions, _old(regions, ["false-positive"]), animals, th
    )
    assert (t.label, t.rule) == (label, rule)
    assert t.hot_k == pytest.approx(heat, abs=0.01)


def test_conflicting_species_are_excluded():
    th, regions = scene(20, [[(f, 50, 50, 4.0) for f in range(15)]])
    old = _old([regions[0], regions[0].copy()], ["possum", "cat"])
    (t,) = transfer.transfer(regions, old, {"possum", "cat"}, th)
    assert (t.label, t.rule) == (transfer.EXCLUDED, "conflict")


def test_new_cold_track_in_an_empty_clip_is_false_positive():
    th, regions = scene(20, [[(f, 50, 50, 0.2) for f in range(15)]])
    (t,) = transfer.transfer(regions, [], set(), th)
    assert (t.label, t.rule) == ("false-positive", "new-fp")


def test_unmodelled_tag_is_other():
    th, regions = scene(20, [[(f, 50, 50, 4.0) for f in range(15)]])
    (t,) = transfer.transfer(
        regions, _old(regions, ["unidentified"]), set(), th
    )
    assert (t.label, t.rule) == (transfer.EXCLUDED, "other")


def test_box_above_the_frame_is_not_read_from_the_far_edge():
    th, _ = scene(5, [])
    th[:, 100:105, 10:20] = th[0, 0, 0] + 900
    above = np.array([[10, -5, 20, -1, f, 1, 0] for f in range(5)])
    assert transfer.hotness(above, th, 100.0) == 0.0
