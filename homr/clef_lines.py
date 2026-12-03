"""
The transformer sometimes reads a C clef on the wrong line, e.g. a tenor clef (C on the 4th
line) as an alto clef (C on the 3rd), and then reads every note of the staff a third off.
A C clef is centred on its line, so where its box sits on the staff tells the line. When
that line differs from the one read, the clef and the notes after it are moved.
"""

import cv2
import numpy as np

from homr.bounding_boxes import (
    BoundingBox,
    RotatedBoundingBox,
    create_rotated_bounding_boxes,
)
from homr.model import Clef, Staff
from homr.simple_logging import eprint
from homr.transformer.vocabulary import EncodedSymbol, empty, nonote
from homr.type_definitions import NDArray

_LETTERS = "CDEFGAB"
_SHARPS = "FCGDAEB"
_FLATS = "BEADGCF"
_LINES = 5


def clef_boxes(clefs_keys: NDArray, unit_size: float) -> list[RotatedBoundingBox]:
    """Boxes of the clefs and keys found by the segmentation. Small gaps are closed first:
    a C clef often comes out in pieces (its two bars and its curls), each too small to keep."""
    size = max(3, round(unit_size / 3))
    mask = (clefs_keys > 0).astype(np.uint8) * 255
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    return create_rotated_bounding_boxes(closed, skip_merging=True, min_size=(5, 5))


def add_clefs_to_staffs(staffs: list[Staff], clefs_keys: NDArray) -> None:
    """Adds to each staff the box of the clef at its start: the leftmost box near its start
    which is about as tall as the staff and not wider than a clef."""
    if len(staffs) == 0:
        return
    boxes = clef_boxes(clefs_keys, float(np.median([s.average_unit_size for s in staffs])))
    for staff in staffs:
        if staff.is_grandstaff:
            continue
        unit = staff.average_unit_size
        best: tuple[float, BoundingBox] | None = None
        for box in boxes:
            corners = cv2.boxPoints(box.box)
            left, right = float(corners[:, 0].min()), float(corners[:, 0].max())
            top, bottom = float(corners[:, 1].min()), float(corners[:, 1].max())
            point = staff.get_at(box.center[0])
            if point is None or len(point.y) != _LINES:
                continue
            if not point.y[0] - unit <= box.center[1] <= point.y[-1] + unit:
                continue
            if left > staff.min_x + 6 * unit:
                continue
            if bottom - top < 3.5 * unit or right - left > 3.5 * unit:  # noqa: PLR2004
                continue
            if best is None or left < best[0]:
                upright = (int(left), int(top), int(right), int(bottom))
                best = (left, BoundingBox(upright, box.contours, box.debug_id))
        if best is not None:
            staff.add_symbol(Clef(best[1]))


def c_clef_line(staff: Staff) -> int | None:
    """The line, 1 at the bottom, on which the clef found on the page is centred."""
    clefs = [s for s in staff.symbols if isinstance(s, Clef)]
    if staff.is_grandstaff or not clefs:
        return None
    clef = min(clefs, key=lambda c: c.center[0])
    point = staff.get_at(clef.center[0])
    if point is None or len(point.y) != _LINES:
        return None
    unit = (point.y[-1] - point.y[0]) / (_LINES - 1)
    line = round((point.y[-1] - clef.center[1]) / unit) + 1
    if (
        not 1 <= line <= _LINES or abs((point.y[-1] - clef.center[1]) / unit + 1 - line) > 0.3
    ):  # noqa: PLR2004
        return None  # between two lines: not a C clef, or not sure
    return line


def _implied(letter: str, fifths: int) -> str:
    if fifths > 0 and letter in _SHARPS[:fifths]:
        return "#"
    if fifths < 0 and letter in _FLATS[:-fifths]:
        return "b"
    return empty


def _move(symbol: EncodedSymbol, steps: int, fifths: int) -> EncodedSymbol:
    letter, octave = symbol.pitch[0], int(symbol.pitch[1:])
    index = _LETTERS.index(letter) + 7 * octave + steps
    new_letter, new_octave = _LETTERS[index % 7], index // 7
    lift = symbol.lift
    if lift == _implied(letter, fifths):  # from the key signature, not printed
        lift = _implied(new_letter, fifths)
    result = symbol.change_lift(lift)
    result.pitch = f"{new_letter}{new_octave}"
    return result


def fix_c_clef(symbols: list[EncodedSymbol], line: int) -> list[EncodedSymbol]:
    """Puts the first clef, if it is a C clef, on the line it was found on, and moves the
    notes up to the next clef with it."""
    start = next((i for i, s in enumerate(symbols) if s.rhythm.startswith("clef")), None)
    if start is None or not symbols[start].rhythm.startswith("clef_C"):
        return symbols
    read_line = int(symbols[start].rhythm[len("clef_C")])
    if read_line == line:
        return symbols
    steps = 2 * (read_line - line)
    eprint(f"C clef on line {line}, not {read_line}: moving the notes {steps} steps")
    result = list(symbols)
    clef = symbols[start].change_lift(symbols[start].lift)
    clef.rhythm = f"clef_C{line}"
    result[start] = clef
    fifths = 0
    for i in range(start + 1, len(result)):
        symbol = result[i]
        if symbol.rhythm.startswith("clef"):
            break
        if symbol.rhythm.startswith("keySignature_"):
            fifths = int(symbol.rhythm.split("_")[1])
        elif symbol.pitch not in (nonote, empty) and len(symbol.pitch) >= 2:  # noqa: PLR2004
            result[i] = _move(symbol, steps, fifths)
    return result
