"""Review galleries: animated track cards with keyboard voting.

Serve the output directory with `tvac.tools.vote_server`: the page sends
every vote to it, retries until it is saved and says so on screen. Opened
from disk, the page warns that votes cannot be saved.
"""

import dataclasses
import html
import os
import re
from collections.abc import Sequence
from importlib import resources

import numpy as np
from PIL import Image
from PIL import ImageDraw

FRAME_SCALE = 2
CROP_PX = 48
CROP_OUT_PX = 236
GAP_PX = 6
MAX_GIF_FRAMES = 45
GIF_MS = 111
BOX_COLOUR = (255, 60, 60)
_PLACEHOLDER = re.compile(r"__(TITLE|INTRO|CARDS)__")


@dataclasses.dataclass(frozen=True)
class Card:
    """One card in a gallery.

    Attributes:
        id: Vote key.
        gif: GIF file name, relative to the gallery directory.
        caption_html: Caption shown above the vote options (trusted HTML).
    """

    id: str
    gif: str
    caption_html: str


def track_gif(
    frames: np.ndarray, boxes: np.ndarray, path: str, border: int = 0
) -> None:
    """Writes a GIF of the full frame with the track box beside a crop.

    The crop is `CROP_PX` square around the box centre and is shifted, not
    padded, at the frame edges, as the model's crops are.

    Args:
        frames: uint8 greyscale video (n, height, width).
        boxes: Rows of `[x1, y1, x2, y2, frame, ...]` in HDF5 coordinates.
        path: Output file.
        border: Pixels cropped from each side of `frames` relative to the
            HDF5 frame; the LILA MP4s need 1.

    Raises:
        ValueError: If no box falls inside the video.
    """
    boxes = boxes[(boxes[:, 4] >= 0) & (boxes[:, 4] < len(frames))]
    if not len(boxes):
        raise ValueError("no boxes inside the video")
    n = min(MAX_GIF_FRAMES, len(boxes))
    pick = boxes[np.linspace(0, len(boxes) - 1, n).round().astype(int)]
    height, width = frames.shape[1:]
    full_size = (width * FRAME_SCALE, height * FRAME_SCALE)
    half = CROP_PX // 2
    out = []
    shift = np.array([border, border, border, border, 0])
    for x1, y1, x2, y2, f in pick[:, :5] - shift:
        im = Image.fromarray(frames[int(f)]).convert("RGB")
        full = im.resize(full_size, Image.Resampling.NEAREST)
        corners = (x1 - 1, y1 - 1, x2 + 1, y2 + 1)
        ImageDraw.Draw(full).rectangle(
            [c * FRAME_SCALE for c in corners], outline=BOX_COLOUR, width=2
        )
        cx = int(np.clip(round((x1 + x2) / 2) - half, 0, width - CROP_PX))
        cy = int(np.clip(round((y1 + y2) / 2) - half, 0, height - CROP_PX))
        crop = im.crop((cx, cy, cx + CROP_PX, cy + CROP_PX)).resize(
            (CROP_OUT_PX, CROP_OUT_PX), Image.Resampling.NEAREST
        )
        canvas = Image.new(
            "RGB",
            (full_size[0] + GAP_PX + CROP_OUT_PX, full_size[1]),
            (20, 20, 20),
        )
        canvas.paste(full, (0, 0))
        canvas.paste(crop, (full_size[0] + GAP_PX, 0))
        out.append(canvas)
    out[0].save(
        path,
        save_all=True,
        append_images=out[1:],
        duration=GIF_MS,
        loop=0,
        optimize=True,
    )


def write_gallery(
    directory: str,
    title: str,
    intro_html: str,
    cards: Sequence[Card],
    options: Sequence[tuple[str, str]],
) -> str:
    """Writes `index.html` for a voting gallery.

    Args:
        directory: Gallery directory (the card GIFs live here).
        title: Page title.
        intro_html: Instructions shown above the cards (trusted HTML).
        cards: The cards, in display order.
        options: (vote value, label) pairs; keys 1–9 select them in order.

    Returns:
        Path of the written page.

    Raises:
        ValueError: If there are more than 9 options or duplicate card ids.
    """
    if len(options) > 9:
        raise ValueError("at most 9 options (keys 1-9)")
    if len({c.id for c in cards}) != len(cards):
        raise ValueError("duplicate card ids")
    blocks = []
    for n, card in enumerate(cards):
        radios = " ".join(
            f'<label><input type="radio" name="v{n}" value="{html.escape(v)}">'
            f"{k}. {html.escape(label)}</label>"
            for k, (v, label) in enumerate(options, start=1)
        )
        blocks.append(
            f'<div class="card"><img src="{html.escape(card.gif)}" '
            f'loading="lazy"><div><b>card {n + 1}</b> &nbsp; '
            f'{card.caption_html}<div class="vote" '
            f'data-id="{html.escape(card.id)}">{radios}</div></div></div>'
        )
    fill = {
        "TITLE": html.escape(title),
        "INTRO": intro_html,
        "CARDS": "\n".join(blocks),
    }
    template = resources.files("tvac.tools").joinpath("gallery_page.html")
    page = _PLACEHOLDER.sub(lambda m: fill[m.group(1)], template.read_text())
    path = os.path.join(directory, "index.html")
    with open(path, "w") as f:
        f.write(page)
    return path
