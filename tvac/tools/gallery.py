"""Review galleries: animated track cards with keyboard voting.

Serve the output directory with `tvac.tools.vote_server`; opening the page
from disk loses votes, because browsers block storage on `file://` pages.
"""

import dataclasses
import html
import os
from collections.abc import Sequence
from importlib import resources

import numpy as np
from PIL import Image
from PIL import ImageDraw

FRAME_SCALE = 2
CROP_PX = 48
CROP_SCALE = 236 / CROP_PX
MAX_GIF_FRAMES = 45
GIF_MS = 111
BOX_COLOUR = (255, 60, 60)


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


def track_gif(frames: np.ndarray, boxes: np.ndarray, path: str) -> None:
    """Writes a GIF of the full frame with the track box beside a crop.

    Args:
        frames: uint8 greyscale video (n, height, width).
        boxes: Rows of `[x1, y1, x2, y2, frame, ...]`.
        path: Output file.
    """
    boxes = boxes[boxes[:, 4] < len(frames)]
    n = min(MAX_GIF_FRAMES, len(boxes))
    pick = boxes[np.linspace(0, len(boxes) - 1, n).round().astype(int)]
    height, width = frames.shape[1:]
    full_size = (width * FRAME_SCALE, height * FRAME_SCALE)
    crop_size = round(CROP_PX * CROP_SCALE)
    out = []
    for x1, y1, x2, y2, f in pick[:, :5]:
        im = Image.fromarray(frames[int(f)]).convert("RGB")
        full = im.resize(full_size, Image.NEAREST)
        ImageDraw.Draw(full).rectangle(
            [
                s * FRAME_SCALE + d
                for s, d in ((x1, -2), (y1, -2), (x2, 2), (y2, 2))
            ],
            outline=BOX_COLOUR,
            width=2,
        )
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        half = CROP_PX // 2
        crop = im.crop((cx - half, cy - half, cx + half, cy + half)).resize(
            (crop_size, crop_size), Image.NEAREST
        )
        canvas = Image.new(
            "RGB", (full_size[0] + 6 + crop_size, full_size[1]), (20, 20, 20)
        )
        canvas.paste(full, (0, 0))
        canvas.paste(crop, (full_size[0] + 6, 0))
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
    storage_key: str,
) -> str:
    """Writes `index.html` for a voting gallery.

    Args:
        directory: Gallery directory (the card GIFs live here).
        title: Page title.
        intro_html: Instructions shown above the cards (trusted HTML).
        cards: The cards, in display order.
        options: (vote value, label) pairs; keys 1–9 select them in order.
        storage_key: Browser-storage key for the votes backup.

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
    template = resources.files("tvac.tools").joinpath("gallery_page.html")
    page = (
        template.read_text()
        .replace("__TITLE__", html.escape(title))
        .replace("__INTRO__", intro_html)
        .replace("__KEY__", '"' + storage_key.replace('"', "") + '"')
        .replace("__CARDS__", "\n".join(blocks))
    )
    path = os.path.join(directory, "index.html")
    with open(path, "w") as f:
        f.write(page)
    return path
