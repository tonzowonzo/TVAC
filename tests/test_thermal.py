import numpy as np
import pytest

from tvac.data import thermal


def test_kelvin_scale_tells_radiometric_from_raw_counts():
    assert thermal.kelvin_scale(np.full((4, 4), 29500, np.uint16)) == 100.0
    assert thermal.kelvin_scale(np.full((4, 4), 3000, np.uint16)) == 49.5


@pytest.mark.parametrize(
    ("kelvin_above_median", "expected"),
    [(0.0, 2 / 16), (-2.0, 0.0), (14.0, 1.0), (6.0, 0.5), (-5.0, 0.0)],
)
def test_delta_t_fixed_scale(kelvin_above_median, expected):
    raw = np.array([29500 + 100 * kelvin_above_median], np.uint16)
    assert thermal.delta_t(raw, 29500, 100.0)[0] == pytest.approx(expected)
