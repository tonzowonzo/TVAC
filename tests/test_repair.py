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


def test_vectorised_split_matches_reference():
    import numpy as np

    def ref_split(regions, heat, src, p):
        n = len(heat)
        if n < 2 * p.min_seg:
            return [(regions, heat, src)]
        best, cut = 0.0, None
        for k in range(p.min_seg, n - p.min_seg):
            a, b = heat[:k], heat[k:]
            diff = abs(a.mean() - b.mean())
            if diff < p.split_drop_k or max(a.mean(), b.mean()) < p.cold_k:
                continue
            sd = (
                np.sqrt((a.var() * len(a) + b.var() * len(b)) / n)
                + repair.SD_FLOOR_K
            )
            if diff / sd > best:
                best, cut = diff / sd, k
        if cut is None or best < p.split_stat:
            return [(regions, heat, src)]
        return ref_split(regions[:cut], heat[:cut], src, p) + ref_split(
            regions[cut:], heat[cut:], src, p
        )

    rng = np.random.default_rng(42)
    p = repair.DEFAULT_PARAMS
    for n in (9, 10, 11, 25, 60):
        for heat in (
            np.full(n, 3.0),
            rng.normal(2.0, 1.5, n),
            np.concatenate([np.full(n // 2, 4.0), np.full(n - n // 2, 0.2)]),
        ):
            regions = np.zeros((n, 7), np.int64)
            regions[:, 4] = np.arange(n)
            got = [len(r) for r, _, _ in repair.split(regions, heat, {0}, p)]
            want = [len(r) for r, _, _ in ref_split(regions, heat, {0}, p)]
            assert got == want
