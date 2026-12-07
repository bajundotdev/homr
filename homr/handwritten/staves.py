"""
Finds hand-drawn staves on a picture: five lines that wave, slope, break and are unevenly
spaced, as drawn with a pen on paper or in a drawing app. homr's own staff detection expects
printed, straight, evenly spaced lines and finds nothing on such pages.

The lines are found as thin, long, roughly horizontal strokes; their centre lines are traced,
broken pieces are joined, and the lines are grouped into staves of five by their spacing.
Each staff comes back as homr's Staff, so homr's dewarping and staff reader can read it.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from homr.model import Staff, StaffPoint
from homr.type_definitions import NDArray

_LINES = 5
_TRACE_STEP = 4  # px between traced points of a line
_MIN_OVERLAP = 0.6  # of the longer line, for two lines to be neighbours in a staff
_GAP_MIN, _GAP_MAX = 0.5, 2.2  # neighbouring lines, in units of the median line distance
_JOIN_GAP = 0.06  # of the page width: the longest break joined within a line


@dataclass
class _Line:
    xs: NDArray  # increasing
    ys: NDArray

    @property
    def left(self) -> float:
        return float(self.xs[0])

    @property
    def right(self) -> float:
        return float(self.xs[-1])

    @property
    def length(self) -> float:
        return self.right - self.left

    def y_at(self, x: NDArray) -> NDArray:
        return np.interp(x, self.xs, self.ys)


def _ink(gray: NDArray) -> NDArray:
    """Ink as 1, paper as 0. Adaptive, so shadows and paper texture in photos don't turn to ink."""
    if gray.ndim == 3:  # noqa: PLR2004
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    block = max(15, (gray.shape[1] // 40) | 1)
    binary = cv2.adaptiveThreshold(
        gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 10
    )
    return binary.astype(np.uint8)


def _vertical_runs(column: NDArray) -> list[tuple[int, int]]:
    """(start, end) of each run of ink in a column, end exclusive."""
    padded = np.concatenate([[0], column, [0]])
    changes = np.flatnonzero(np.diff(padded))
    return list(zip(changes[::2], changes[1::2], strict=True))


def _pen_width(ink: NDArray) -> int:
    """The most common thickness of ink, measured down sampled columns."""
    counts: dict[int, int] = {}
    for x in range(0, ink.shape[1], max(1, ink.shape[1] // 200)):
        for start, end in _vertical_runs(ink[:, x]):
            counts[end - start] = counts.get(end - start, 0) + 1
    if not counts:
        return 1
    return max(1, max(counts, key=lambda n: (counts[n], -n)))


def _line_pieces(ink: NDArray, pen: int) -> list[_Line]:
    """Thin, long, roughly horizontal strokes, each traced along its centre."""
    height, width = ink.shape
    grow = 2
    tall = cv2.dilate(ink, np.ones((2 * grow + 1, 1), np.uint8))
    length = max(12, width // 60)
    horizontal = cv2.morphologyEx(tall, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    # Cut away thick blobs (noteheads, beams) so they don't join two lines into one piece
    thickest = int(2.5 * pen) + 2 * grow
    for x in range(width):
        for start, end in _vertical_runs(horizontal[:, x]):
            if end - start > thickest:
                horizontal[start:end, x] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(horizontal, connectivity=8)
    pieces = []
    for label in range(1, count):
        left, top, w, h, _area = stats[label]
        if w < max(12, 4 * pen) or w < 2 * h:
            continue
        piece = labels[top : top + h, left : left + w] == label
        xs, ys = [], []
        for dx in range(0, w, _TRACE_STEP):
            rows = np.flatnonzero(piece[:, dx] & (ink[top : top + h, left + dx] > 0))
            if len(rows):
                xs.append(left + dx)
                ys.append(top + float(np.median(rows)))
        if len(xs) >= 2:  # noqa: PLR2004
            pieces.append(_Line(np.array(xs, float), np.array(ys, float)))
    return pieces


def _slope(line: _Line, at_end: bool) -> float:
    """Over the last (or first) 30 traced points, so a bend at the very end doesn't steer it."""
    n = min(len(line.xs), 30)
    xs, ys = (line.xs[-n:], line.ys[-n:]) if at_end else (line.xs[:n], line.ys[:n])
    if xs[-1] - xs[0] < 1:
        return 0.0
    return float(np.polyfit(xs, ys, 1)[0])


def _join(pieces: list[_Line], width: int, pen: int) -> list[_Line]:
    """Joins pieces of one broken line, end to end, nearest first."""
    lines = sorted(pieces, key=lambda p: p.left)
    longest_gap = _JOIN_GAP * width
    # Per line, in the order of `lines`: its ends and the slope at its end, computed once
    lefts = np.array([line.left for line in lines], float)
    rights = np.array([line.right for line in lines], float)
    first_ys = np.array([line.ys[0] for line in lines], float)
    last_ys = np.array([line.ys[-1] for line in lines], float)
    slopes = np.array([_slope(line, at_end=True) for line in lines], float)
    while len(lines) > 1:
        gap = lefts[None, :] - rights[:, None]  # gap[i, j]: from the end of i to the start of j
        # The line goes on straight or along its slope, whichever fits better: the ends
        # next to a cut often bend into the edge of the notehead that cut them
        expected = last_ys[:, None] + slopes[:, None] * np.maximum(gap, 0)
        miss = np.minimum(
            np.abs(expected - first_ys[None, :]), np.abs(last_ys[:, None] - first_ys[None, :])
        )
        fits = (gap >= -2 * _TRACE_STEP) & (gap <= longest_gap) & (miss <= 3 * pen)
        np.fill_diagonal(fits, False)
        if not fits.any():
            break
        # The smallest gap + miss; argmin takes the first of equals, i.e. the earliest (i, j)
        i, j = np.unravel_index(np.argmin(np.where(fits, gap + miss, np.inf)), gap.shape)
        a, b = lines[i], lines[j]
        keep = b.xs > a.right
        merged = _Line(np.concatenate([a.xs, b.xs[keep]]), np.concatenate([a.ys, b.ys[keep]]))
        rest = np.array([k for k in range(len(lines)) if k not in (i, j)], dtype=int)
        lines = [lines[k] for k in rest]
        lefts, rights = lefts[rest], rights[rest]
        first_ys, last_ys, slopes = first_ys[rest], last_ys[rest], slopes[rest]
        # Where a stable sort of the line list would put the merged line, appended last
        at = int(np.searchsorted(lefts, merged.left, side="right"))
        lines.insert(at, merged)
        lefts = np.insert(lefts, at, merged.left)
        rights = np.insert(rights, at, merged.right)
        first_ys = np.insert(first_ys, at, merged.ys[0])
        last_ys = np.insert(last_ys, at, merged.ys[-1])
        slopes = np.insert(slopes, at, _slope(merged, at_end=True))
    return lines


def _overlap(a: _Line, b: _Line) -> NDArray:
    left, right = max(a.left, b.left), min(a.right, b.right)
    if right - left < max(a.length, b.length) * _MIN_OVERLAP:
        return np.array([])
    return np.arange(left, right, _TRACE_STEP, dtype=float)


def _distance(upper: _Line, lower: _Line, xs: NDArray) -> float:
    return float(np.median(lower.y_at(xs) - upper.y_at(xs)))


def _unit(lines: list[_Line]) -> float | None:
    """The usual distance between neighbouring lines: the median of each line's nearest below."""
    gaps = []
    for a in lines:
        below = [
            d
            for b in lines
            if b is not a and len(xs := _overlap(a, b)) and (d := _distance(a, b, xs)) > 0
        ]
        if below:
            gaps.append(min(below))
    return float(np.median(gaps)) if gaps else None


def _chains(lines: list[_Line], unit: float) -> list[list[_Line]]:
    """Lines linked to their nearest neighbour below when both agree, top to bottom."""
    below: dict[int, int] = {}
    above: dict[int, int] = {}
    for i, a in enumerate(lines):
        options = []
        for j, b in enumerate(lines):
            xs = _overlap(a, b) if i != j else np.array([])
            if len(xs) and _GAP_MIN * unit <= (d := _distance(a, b, xs)) <= _GAP_MAX * unit:
                options.append((d, j))
        if options:
            below[i] = min(options)[1]
    for i, j in below.items():
        if j not in above or _distance(
            lines[i], lines[j], _overlap(lines[i], lines[j])
        ) < _distance(lines[above[j]], lines[j], _overlap(lines[above[j]], lines[j])):
            above[j] = i
    chains = []
    for start in range(len(lines)):
        if start in above and below.get(above[start]) == start:
            continue  # not the top of a chain
        chain = [start]
        while (nxt := below.get(chain[-1])) is not None and above.get(nxt) == chain[-1]:
            chain.append(nxt)
        chains.append([lines[k] for k in chain])
    return chains


def _evenness(group: list[_Line]) -> float:
    gaps = [_distance(a, b, _overlap(a, b)) for a, b in zip(group, group[1:], strict=False)]
    return max(gaps) / min(gaps)


def _staves_in_chain(chain: list[_Line]) -> list[list[_Line]]:
    """Fives of lines: a chain of more than five is cut where the most even five are."""
    if len(chain) < _LINES:
        return []
    if len(chain) == _LINES:
        return [chain]
    best = min(range(len(chain) - _LINES + 1), key=lambda k: _evenness(chain[k : k + _LINES]))
    return (
        _staves_in_chain(chain[:best])
        + [chain[best : best + _LINES]]
        + _staves_in_chain(chain[best + _LINES :])
    )


def _to_staff(group: list[_Line], unit: float) -> Staff:
    left = float(np.median([line.left for line in group]))
    right = float(np.median([line.right for line in group]))
    xs = np.arange(left, right + 1, max(1, round(unit)), dtype=float)
    middle = group[_LINES // 2]
    rows = []
    for line in group:
        y = line.y_at(xs)
        outside = (xs < line.left) | (xs > line.right)
        if outside.any():  # keep this line's distance to the middle line from its nearest end
            end = np.where(xs < line.left, line.left, line.right)
            y[outside] = (middle.y_at(xs) + (line.y_at(end) - middle.y_at(end)))[outside]
        rows.append(y)
    grid = []
    for k, x in enumerate(xs):
        dx = 1.0
        angle = math.degrees(
            math.atan2(
                float(middle.y_at(np.array([x + dx]))[0] - middle.y_at(np.array([x]))[0]), dx
            )
        )
        grid.append(StaffPoint(float(x), sorted(float(row[k]) for row in rows), angle))
    return Staff(grid)


def find_staves(gray: NDArray) -> list[Staff]:
    """The hand-drawn staves on a picture, top to bottom; [] when there are none."""
    ink = _ink(gray)
    pen = _pen_width(ink)
    lines = _join(_line_pieces(ink, pen), ink.shape[1], pen)
    lines = [line for line in lines if line.length >= ink.shape[1] * 0.05]
    unit = _unit(lines)
    if unit is None:
        return []
    groups = [group for chain in _chains(lines, unit) for group in _staves_in_chain(chain)]
    staves = [_to_staff(group, unit) for group in groups]
    return sorted(staves, key=lambda s: s.min_y)
