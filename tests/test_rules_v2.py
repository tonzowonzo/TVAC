import dataclasses

import numpy as np
import pytest
from labels_scene import scene

from tvac.labels import transfer

V1, V2 = transfer.RULES_V1, transfer.RULES_V2
BLOCKING = dataclasses.replace(V2, block_tracked_species=True)


def _old(regions, labels):
    return [
        transfer.LabelledTrack(i, r, lab)
        for i, (r, lab) in enumerate(zip(regions, labels, strict=True))
    ]


def _run(regions, old, animals, th, rules, animalness=None, cut_off=None):
    if animalness is None and rules.min_animalness is not None:
        animalness = [0.9] * len(regions)
    if cut_off is None and rules.exclude_cold_tails:
        cut_off = [False] * len(regions)
    return transfer.transfer(
        regions,
        old,
        animals,
        th,
        rules=rules,
        animalness=animalness,
        cut_off=cut_off,
    )


@pytest.mark.parametrize(
    ("label", "cut", "expected"),
    [
        ("possum", True, (transfer.EXCLUDED, "animal-cold")),
        ("possum", False, ("possum", "animal")),
        ("insect", True, ("insect", "animal")),
    ],
)
def test_only_cold_tails_are_excluded_in_v2(label, cut, expected):
    th, regions = scene(20, [[(f, 50, 50, 0.2) for f in range(15)]])
    old = _old(regions, [label])
    (v1,) = _run(regions, old, {label}, th, V1)
    (v2,) = _run(regions, old, {label}, th, V2, cut_off=[cut])
    assert (v1.label, v1.rule) == (label, "animal")
    assert (v2.label, v2.rule) == expected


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


def test_species_block_is_off_in_v2_and_works_when_enabled(fp_beside_possum):
    th, regions, old = fp_beside_possum
    v1 = _run(regions, old, {"possum"}, th, V1)
    v2 = _run(regions, old, {"possum"}, th, V2)
    blocked = _run(regions, old, {"possum"}, th, BLOCKING)
    assert [t.rule for t in v1] == ["animal", "clip-animal"]
    assert (v2[1].label, v2[1].rule) == ("possum", "clip-animal")
    assert (blocked[1].label, blocked[1].rule) == (
        "false-positive",
        "fp-species-tracked",
    )


def test_block_allows_flips_when_the_animal_is_elsewhere_in_time():
    possum = [(f, 30, 30, 5.0) for f in range(10)]
    blob = [(f, 120, 90, 4.0) for f in range(12, 20)]
    th, regions = scene(20, [possum, blob])
    old = _old(regions, ["possum", "false-positive"])
    out = _run(regions, old, {"possum"}, th, BLOCKING)
    assert (out[1].label, out[1].rule) == ("possum", "clip-animal")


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


def test_v2_needs_animalness_and_cut_off_flags():
    th, regions = scene(20, [[(f, 50, 50, 4.0) for f in range(15)]])
    with pytest.raises(ValueError, match="need animal-ness"):
        transfer.transfer(regions, [], set(), th, rules=V2, cut_off=[False])
    with pytest.raises(ValueError, match="need cut-off"):
        transfer.transfer(regions, [], set(), th, rules=V2, animalness=[0.9])


def test_animalness_gate_keeps_the_boundary():
    th, regions = scene(20, [[(f, 50, 50, 4.0) for f in range(15)]])
    old = _old(regions, ["false-positive"])
    (t,) = _run(regions, old, {"possum"}, th, V2, animalness=[0.5])
    assert (t.label, t.rule) == ("possum", "clip-animal")
