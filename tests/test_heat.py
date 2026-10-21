import numpy as np
import pytest

from tvac.features import heat


def _clip(base, delta):
    th = np.full((4, 120, 160), base, np.uint16)
    th[:, 50:60, 70:80] = base + delta
    regions = np.array([[70, 50, 80, 60, f, 30 + f, 0] for f in range(4)])
    return th, regions


def test_radiometric_heat_and_absolute_temperature():
    th, regions = _clip(29315, 500)
    f = heat.track_heat_features(th, regions, np.array([], int), 100.0)
    assert f["hdf_dt_max_med"] == pytest.approx(5.0)
    assert f["hdf_ambient_c"] == pytest.approx(20.0)
    assert f["hdf_t_abs_max_c"] == pytest.approx(25.0)
    assert f["hdf_box_aspect_med"] == 1.0
    assert f["hdf_mass_med"] == 31.5


def test_raw_counts_have_no_absolute_temperature():
    th, regions = _clip(3000, 99)
    f = heat.track_heat_features(th, regions, np.array([1]), 49.5)
    assert f["hdf_dt_max_med"] == pytest.approx(2.0)
    assert np.isnan(f["hdf_ambient_c"])
    assert f["hdf_ffc_frac"] == 0.25


def test_clip_context():
    frame = np.full((2, 2), 29500, np.uint16)
    c = heat.clip_context("2022-04-26T18:00:00+12:00", "lepton3.5", frame)
    assert c["hdf_radiometric"] == 1.0
    assert c["hdf_model_35"] == 1.0
    assert c["hdf_hour_sin"] == pytest.approx(-1.0)
    assert c["hdf_month"] == 4
