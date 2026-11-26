from labels_scene import scene

from tvac.labels import repair


def test_splits_where_the_animal_leaves():
    track = [(f, 40, 40, 5.0 if f < 12 else 0.0) for f in range(24)]
    th, regions = scene(30, [track])
    pieces = repair.repair_clip(regions, th, 100.0)
    assert [len(p.regions) for p in pieces] == [12, 12]
    assert [p.cold for p in pieces] == [False, True]
    assert all(p.src == (0,) for p in pieces)


def test_small_heat_drop_is_not_split():
    track = [(f, 40, 40, 3.0 if f < 12 else 2.5) for f in range(24)]
    th, regions = scene(30, [track])
    assert len(repair.repair_clip(regions, th, 100.0)) == 1


def test_merges_fragments_of_one_moving_animal():
    a = [(f, 20 + 2 * f, 60, 4.0) for f in range(10)]
    b = [(f, 20 + 2 * f, 60, 4.0) for f in range(15, 25)]
    th, regions = scene(30, [b, a])
    pieces = repair.repair_clip(regions, th, 100.0)
    assert len(pieces) == 1
    assert pieces[0].src == (0, 1)
    assert len(pieces[0].regions) == 20


def test_does_not_merge_distant_or_cold_fragments():
    a = [(f, 20 + 2 * f, 60, 4.0) for f in range(10)]
    far = [(f, 20 + 2 * f, 110, 4.0) for f in range(15, 25)]
    cold = [(f, 20 + 2 * f, 60, 0.2) for f in range(15, 25)]
    for b in (far, cold):
        th, regions = scene(30, [a, b])
        assert len(repair.repair_clip(regions, th, 100.0)) == 2


def test_flags_cooling_stationary_footprint():
    footprint = [(f, 80, 80, 1.8 - 0.05 * f) for f in range(20)]
    animal = [(f, 30 + f, 30, 5.0) for f in range(20)]
    th, regions = scene(20, [footprint, animal])
    by_src = {p.src: p for p in repair.repair_clip(regions, th, 100.0)}
    assert by_src[(0,)].footprint
    assert not by_src[(1,)].footprint


def test_flags_cold_duplicate_beside_a_hot_track():
    animal = [(f, 30 + f, 30, 5.0) for f in range(20)]
    th, regions = scene(20, [animal])
    ghost = regions[0].copy()
    ghost[:, 0] += 7
    ghost[:, 2] = ghost[:, 0] + 2
    ghost[:, 1] += 2
    ghost[:, 3] = ghost[:, 1] + 2
    pieces = repair.repair_clip([regions[0], ghost], th, 100.0)
    by_src = {p.src: p for p in pieces}
    assert by_src[(1,)].cold and by_src[(1,)].duplicate
    assert not by_src[(0,)].duplicate


def test_drops_tracks_with_too_few_boxes():
    th, regions = scene(10, [[(0, 40, 40, 5.0), (1, 40, 40, 5.0)]])
    assert repair.repair_clip(regions, th, 100.0) == []


def test_drops_negative_frame_boxes():
    track = [(f, 40, 40, 5.0) for f in range(5)]
    th, regions = scene(10, [track])
    bad = regions[0].copy()
    bad[0, 4] = -1
    pieces = repair.repair_clip([bad], th, 100.0)
    assert len(pieces) == 1 and len(pieces[0].regions) == 4
    assert (pieces[0].regions[:, 4] >= 0).all()
