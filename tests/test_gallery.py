import pathlib
import re

import numpy as np
import pytest
from PIL import Image

from tvac.tools import gallery

OPTIONS = [("animal", "on the animal"), ("not_animal", "not on an animal")]


def test_write_gallery_has_one_vote_block_per_card(tmp_path):
    cards = [
        gallery.Card(f"c{i}", f"c{i}.gif", "<b>possum</b>") for i in range(3)
    ]
    path = gallery.write_gallery(
        str(tmp_path), "Check", "<p>hi</p>", cards, OPTIONS, "k"
    )
    page = pathlib.Path(path).read_text()
    assert re.findall(r'data-id="(c\d)"', page) == ["c0", "c1", "c2"]
    assert page.count('value="not_animal"') == 3
    assert "2. not on an animal" in page
    assert 'const K = "k";' in page


@pytest.mark.parametrize(
    ("cards", "options"),
    [
        ([gallery.Card("a", "a.gif", "")] * 2, OPTIONS),
        ([gallery.Card("a", "a.gif", "")], [("x", "y")] * 10),
    ],
)
def test_write_gallery_rejects_bad_input(tmp_path, cards, options):
    with pytest.raises(ValueError):
        gallery.write_gallery(str(tmp_path), "t", "", cards, options, "k")


def test_track_gif_frames_and_size(tmp_path):
    frames = np.zeros((60, 118, 158), np.uint8)
    frames[:, 0, :60] = np.arange(60)[:, None]
    boxes = np.array([[40, 40, 50, 50, f, 0, 0] for f in range(0, 70)])
    gallery.track_gif(frames, boxes, str(tmp_path / "t.gif"))
    im = Image.open(tmp_path / "t.gif")
    assert im.n_frames == 45
    assert im.size == (158 * 2 + 6 + 236, 118 * 2)
