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
        str(tmp_path), "__INTRO__", "<p>hi</p>", cards, OPTIONS
    )
    page = pathlib.Path(path).read_text()
    assert re.findall(r'data-id="(c\d)"', page) == ["c0", "c1", "c2"]
    assert page.count('value="not_animal"') == 3
    assert "2. not on an animal" in page
    assert page.count("<p>hi</p>") == 1
    assert "<h1>__INTRO__</h1>" in page
    assert "localStorage" not in page


@pytest.mark.parametrize(
    ("cards", "options"),
    [
        ([gallery.Card("a", "a.gif", "")] * 2, OPTIONS),
        ([gallery.Card("a", "a.gif", "")], [("x", "y")] * 10),
    ],
)
def test_write_gallery_rejects_bad_input(tmp_path, cards, options):
    with pytest.raises(ValueError):
        gallery.write_gallery(str(tmp_path), "t", "", cards, options)


def test_track_gif_frames_and_size(tmp_path):
    frames = np.zeros((60, 120, 160), np.uint8)
    frames[:, 0, :60] = np.arange(60)[:, None]
    boxes = np.array([[40, 40, 50, 50, f, 0, 0] for f in range(-3, 70)])
    gallery.track_gif(frames, boxes, str(tmp_path / "t.gif"))
    im = Image.open(tmp_path / "t.gif")
    assert im.n_frames == 45
    assert im.size == (160 * 2 + 6 + 236, 120 * 2)


@pytest.mark.parametrize("border", [0, 1])
def test_track_gif_box_lands_on_the_target(tmp_path, border):
    hdf_frame = np.zeros((120, 160), np.uint8)
    hdf_frame[40:50, 40:50] = 255
    frames = hdf_frame[border : 120 - border, border : 160 - border][None]
    boxes = np.array([[40, 40, 50, 50, 0, 0, 0]])
    gallery.track_gif(frames, boxes, str(tmp_path / "t.gif"), border=border)
    im = np.asarray(Image.open(tmp_path / "t.gif").convert("RGB"))
    red = (im[..., 0] > 200) & (im[..., 1] < 100)
    ys, xs = np.where(red[:, : frames.shape[2] * 2])
    assert (xs.min(), ys.min()) == (2 * (39 - border), 2 * (39 - border))
    assert im[2 * (45 - border), 2 * (45 - border)].tolist() == [255] * 3


def test_track_gif_rejects_tracks_outside_the_video(tmp_path):
    frames = np.zeros((5, 120, 160), np.uint8)
    with pytest.raises(ValueError, match="no boxes"):
        gallery.track_gif(frames, np.array([[1, 1, 5, 5, 9, 0, 0]]), "x.gif")
