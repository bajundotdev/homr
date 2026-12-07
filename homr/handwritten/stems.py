"""
Finds out on the picture whether a note was drawn with a stem: the reader is not asked, it
is the ink around the head that tells. A filled head without a stem is a slip of the hand.
"""

import numpy as np

from homr.handwritten.staves import _ink
from homr.type_definitions import NDArray

# Hand-drawn stems can be as short as two staff spaces; the stroke through the head adds
# about half a unit more, while a lone head with the lines it touches stays under 1.5 units.
_STEM_LENGTH = 2.0  # units, the shortest near-vertical stroke which is a stem
_STEM_REACH = 0.6  # units: how far from the head's centre the stroke must come
# The reader's head position can be ~1.3 units off the drawn head, and a stem stands at the
# head's edge, about half a unit from its centre: 1.3 + 0.5 = 1.8.
_STEM_COLUMNS = 1.8  # units either side of the head's centre where the stroke must pass
_STEM_LEAN = 1.0  # units further sideways a leaning stroke may drift outside those columns
_FILLED_RADIUS = 0.35  # units
_FILLED_SHARE = 0.6


def _as_ink(picture: NDArray) -> NDArray:
    """The ink of a greyscale picture; a picture which is ink already (0 and 1) is kept."""
    if (
        picture.dtype == np.uint8 and picture.ndim == 2 and picture.max(initial=0) <= 1
    ):  # noqa: PLR2004
        return picture
    return _ink(picture)


def _longest_strokes(ink: NDArray) -> NDArray:
    """
    For each ink pixel, the vertical extent of the longest 8-connected stroke through it which
    goes one row at a time and moves at most one column per row: hand-drawn stems lean, so a
    single column holds only pieces of them. A horizontal line adds only its thickness.
    """
    height = ink.shape[0]
    on = ink.astype(bool)
    down = np.zeros(ink.shape, np.int32)  # the stroke's rows above and including this one
    up = np.zeros(ink.shape, np.int32)  # the stroke's rows below and including this one
    for rows, steps in ((down, range(height)), (up, range(height - 1, -1, -1))):
        previous = np.zeros(ink.shape[1], np.int32)
        for row in steps:
            reach = previous.copy()
            reach[1:] = np.maximum(reach[1:], previous[:-1])
            reach[:-1] = np.maximum(reach[:-1], previous[1:])
            rows[row] = np.where(on[row], reach + 1, 0)
            previous = rows[row]
    return np.where(on, down + up - 1, 0)


def has_stem(gray: NDArray, x: float, y: float, unit: float) -> bool | None:
    """
    Whether a near-vertical ink stroke of at least 2 units passes within 0.6 units of the
    head's centre in height, in a column within 1.8 units of it; the stroke may lean a unit
    further out. None when the head is outside the picture.
    gray is a greyscale picture, or the ink of one as _ink makes it.
    """
    height, width = gray.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        return None
    ink = _as_ink(gray)
    reach = _STEM_LENGTH + _STEM_REACH
    left = max(0, int(round(x - (_STEM_COLUMNS + _STEM_LEAN) * unit)))
    right = min(width, int(round(x + (_STEM_COLUMNS + _STEM_LEAN) * unit)) + 1)
    top = max(0, int(round(y - reach * unit)))
    bottom = min(height, int(round(y + reach * unit)) + 1)
    strokes = _longest_strokes(ink[top:bottom, left:right])
    first = max(0, int(round(x - _STEM_COLUMNS * unit)) - left)
    last = min(right, int(round(x + _STEM_COLUMNS * unit)) + 1) - left
    high = max(0, int(round(y - _STEM_REACH * unit)) - top)
    low = min(bottom, int(round(y + _STEM_REACH * unit)) + 1) - top
    near = strokes[high:low, first:last]
    return bool(near.size and near.max() >= _STEM_LENGTH * unit)


def head_filled(gray: NDArray, x: float, y: float, unit: float) -> bool:
    """Whether at least 60 % of the pixels within 0.35 units of the centre are ink."""
    height, width = gray.shape[:2]
    ink = _as_ink(gray)
    radius = _FILLED_RADIUS * unit
    top, bottom = max(0, int(np.floor(y - radius))), min(height, int(np.ceil(y + radius)) + 1)
    left, right = max(0, int(np.floor(x - radius))), min(width, int(np.ceil(x + radius)) + 1)
    if top >= bottom or left >= right:
        return False
    ys, xs = np.mgrid[top:bottom, left:right]
    inside = (xs - x) ** 2 + (ys - y) ** 2 <= radius**2
    if not inside.any():
        return False
    return bool(ink[top:bottom, left:right][inside].mean() >= _FILLED_SHARE)


def is_slip(stem: bool | None, filled: bool, kind: str) -> bool:
    """A note without a stem is a slip, unless it is a hollow whole note."""
    if stem is not False:
        return False
    return filled or kind != "whole"


def note_kind(rhythm: str) -> str:
    """whole, half or quarter (any shorter note) from a rhythm token like note_4."""
    digits = "".join(c for c in rhythm.removeprefix("note_") if c.isdigit())
    return {"1": "whole", "2": "half"}.get(digits, "quarter")
