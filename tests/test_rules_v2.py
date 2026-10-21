import numpy as np
import pytest
from labels_scene import scene

from tvac.labels import transfer

V1, V2 = transfer.RULES_V1, transfer.RULES_V2


def _old(regions, labels):
    return [
        transfer.LabelledTrack(i, r, lab)
        for i, (r, lab) in enumerate(zip(regions, labels, strict=True))
    ]


def _run(regions, old, animals, th, rules, animalness=None):
    if animalness is None and rules.min_animalness is not None:
        animalness = [0.9] * len(regions)
    return transfer.transfer(
        regions, old, animals, th, rules=rules, animalness=animalness
    )


def test_cold_piece_on_an_animal_track_is_excluded_in_v2():
    th, regions = scene(20, [[(f, 50, 50, 0.2) for f in range(15)]])
    old = _old(regions, ["possum"])
    (v1,) = _run(regions, old, {"possum"}, th, V1)
    (v2,) = _run(regions, old, {"possum"}, th, V2)
    assert (v1.label, v1.rule) == ("possum", "animal")
    assert (v2.label, v2.rule) == (transfer.EXCLUDED, "animal-cold")


def test_merged_fragments_keep_their_class_in_v2():
    track = [(f, 20 + 2 * f, 50, 4.0) for f in range(30)]
    th, (whole,) = scene(30, [track])
    old = _old([whole[:10], whole[10:20], whole[20:]], ["possum"] * 3)
    (v1,) = _run([whole], old, {"possum"}, th, V1)
    (v2,) = _run([whole], old, {"possum"}, th, V2)
    assert v1.rule == "unmatched"
    assert (v2.label, v2.rule, v2.cover) == ("possum", "animal", 1.0)


@pytest.fixture
def fp_beside_possum():
    possum = [(f, 30, 30, 5.0) for f in range(20)]
    blob = [(f, 120, 90, 4.0) for f in range(5, 15)]
    th, regions = scene(20, [possum, blob])
    return th, regions, _old(regions, ["possum", "false-positive"])


def test_no_flip_while_the_species_is_tracked_at_the_same_time(
    fp_beside_possum,
):
    th, regions, old = fp_beside_possum
    v1 = _run(regions, old, {"possum"}, th, V1)
    v2 = _run(regions, old, {"possum"}, th, V2)
    assert [t.rule for t in v1] == ["animal", "clip-animal"]
    assert v1[1].label == "possum"
    assert (v2[1].label, v2[1].rule) == ("false-positive", "fp-species-tracked")


def test_flip_allowed_when_the_tracked_animal_is_elsewhere_in_time():
    possum = [(f, 30, 30, 5.0) for f in range(10)]
    blob = [(f, 120, 90, 4.0) for f in range(12, 20)]
    th, regions = scene(20, [possum, blob])
    old = _old(regions, ["possum", "false-positive"])
    v2 = _run(regions, old, {"possum"}, th, V2)
    assert (v2[1].label, v2[1].rule) == ("possum", "clip-animal")


def test_heat_never_flips_to_insect_in_v2():
    th, regions = scene(20, [[(f, 50, 50, 4.0) for f in range(15)]])
    old = _old(regions, ["false-positive"])
    (v1,) = _run(regions, old, {"insect"}, th, V1)
    (v2,) = _run(regions, old, {"insect"}, th, V2)
    assert v1.label == "insect"
    assert (v2.label, v2.rule) == ("false-positive", "fp-no-heat-evidence")


@pytest.mark.parametrize(
    ("a", "label", "rule"),
    [
        (0.9, "possum", "clip-animal"),
        (0.3, "false-positive", "clip-animal-rejected"),
        (np.nan, transfer.EXCLUDED, "clip-animal-unverified"),
    ],
)
def test_animalness_gate(a, label, rule):
    th, regions = scene(20, [[(f, 50, 50, 4.0) for f in range(15)]])
    old = _old(regions, ["false-positive"])
    (t,) = _run(regions, old, {"possum"}, th, V2, animalness=[a])
    assert (t.label, t.rule) == (label, rule)


def test_v2_needs_animalness():
    th, regions = scene(20, [[(f, 50, 50, 4.0) for f in range(15)]])
    with pytest.raises(ValueError, match="need animal-ness"):
        transfer.transfer(regions, [], set(), th, rules=V2)
