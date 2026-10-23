import pytest

from tvac.data import classes


def test_seventeen_classes_are_cacophonys_sixteen_plus_insect():
    assert len(classes.CLASSES) == 17
    assert set(classes.CLASSES) - set(classes.CACOPHONY_CLASSES) == {"insect"}


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (["rat"], "rodent"),
        (["rat", "mouse"], "rodent"),
        (["stoat"], "mustelid"),
        (["hare", "rabbit"], "leporidae"),
        (["possum"], "possum"),
        (["rat", "cat"], None),
        (["bird/kiwi"], "kiwi"),
        (["bird", "bird/kiwi"], None),
        (["unidentified"], None),
        (["goat"], None),
        ([], None),
    ],
)
def test_track_class(tags, expected):
    assert classes.track_class(tags) == expected


def test_regroup_is_read_only():
    with pytest.raises(TypeError):
        classes.regroup()["rat"] = "cat"
