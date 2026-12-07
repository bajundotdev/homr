"""
Measures the look of a hand-drawn staff (spacing, pen width, line wobble, slope, spacing spread,
top-line drift and notehead width) and redraws a printed Verovio staff crop to imitate that hand.
"""

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from homr.handwritten.staves import _ink, _pen_width, find_staves
from homr.type_definitions import NDArray

Box = tuple[float, float, float, float]
Lines = Callable[[float], list[float]]
_DEFAULT_PEN = 3
_DEFAULT_NOTEHEAD_SCALE = 1.3


class NotFiveLines(ValueError):
    """A printed crop whose staff isn't one staff of five lines, such as a grand staff."""


def draw_hand_staff(  # noqa: PLR0913
    image: NDArray,
    top: float,
    left: int,
    right: int,
    unit: float,
    wobble: float,
    slope: float,
    rng: np.random.Generator,
    gaps: bool = False,
    top_drift: float = 1.0,
    pen: int = _DEFAULT_PEN,
    spacing_jitter: float = 0.2,
) -> Lines:
    """
    Draws five hand-drawn staff lines: a sine wobble, a slope in degrees, spacing varying by up to
    spacing_jitter of a unit, and with top_drift the top line's gap growing from one unit to
    top_drift units from left to right. Returns the y of the five drawn lines at an x.
    """
    jitter = max(0.0, float(spacing_jitter))
    spacing = unit * (1 + rng.uniform(-jitter, jitter, size=4))
    offsets = np.concatenate([[0.0], np.cumsum(spacing)])
    phases = rng.uniform(0, 2 * math.pi, size=5)
    tilt = math.tan(math.radians(slope))
    span = max(1, right - left)
    # OpenCV polylines adds +1 px to stroke height for thickness >= 2; subtracting 1 matches pen px
    thickness = 1 if round(pen) <= 1 else int(round(pen)) - 1

    def lines(x: float) -> list[float]:
        along = (x - left) / span
        result = []
        for k in range(5):
            base = float(offsets[k]) - (unit * (top_drift - 1) * along if k == 0 else 0.0)
            y = (
                top
                + base
                + tilt * (x - left)
                + wobble * math.sin(2 * math.pi * x / 180 + float(phases[k]))
            )
            result.append(y)
        return result

    for k in range(5):
        xs = np.arange(left, right + 1, 2)
        points = np.array([[x, round(lines(float(x))[k])] for x in xs], dtype=np.int32)
        if not gaps:
            cv2.polylines(image, [points], False, 0, thickness)
            continue
        i = 0
        while i < len(points) - 1:
            dash = int(rng.integers(8, 31))
            cv2.polylines(image, [points[i : i + dash]], False, 0, thickness)
            i += dash + max(1, int(dash * 0.25))
    return lines


@dataclass
class HandStyle:
    unit: float
    pen: float
    wobble: float
    spacing_jitter: float
    slope: float
    top_drift: float
    notehead_scale: float

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "HandStyle":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            unit=float(raw["unit"]),
            pen=float(raw["pen"]),
            wobble=float(raw["wobble"]),
            spacing_jitter=float(raw["spacing_jitter"]),
            slope=float(raw["slope"]),
            top_drift=float(raw["top_drift"]),
            notehead_scale=float(raw["notehead_scale"]),
        )


def _measure_notehead_scale(ink: NDArray, unit: float, pen: int) -> float:
    """Median width over unit of filled blobs about a unit high, removing thin lines first."""
    line_len = max(12, round(1.5 * unit))
    lines_only = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, line_len), np.uint8))
    thick_ink = ink.copy()
    thick_ink[lines_only > 0] = 0
    # Open away thin vertical stems so noteheads stand alone as filled blobs
    stem_thick = max(1, int(round(1.6 * pen)))
    blobs = cv2.morphologyEx(
        thick_ink,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (stem_thick + 2, stem_thick + 2)),
    )
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    widths: list[float] = []
    for label in range(1, count):
        _x, _y, w, h, area = stats[label]
        fill = area / max(1, w * h)
        if h >= 0.75 * unit and 0.5 * unit <= w <= 2.6 * unit and fill >= 0.45:
            widths.append(float(w))
    if not widths:
        return _DEFAULT_NOTEHEAD_SCALE
    return float(np.median(widths)) / unit


def measure_style(gray: NDArray) -> HandStyle:
    """Measures HandStyle from a picture containing a hand-drawn staff."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    staves = find_staves(gray)
    if not staves:
        raise ValueError("No hand-drawn staff found to measure style.")
    staff = max(staves, key=lambda s: s.max_x - s.min_x)
    ink = _ink(gray)
    pen = _pen_width(ink)

    xs = np.array([p.x for p in staff.grid], dtype=float)
    rows = np.array([p.y for p in staff.grid], dtype=float)  # shape (N, 5)
    all_gaps = np.diff(rows, axis=1)
    unit = float(np.median(all_gaps))

    line_medians = np.median(all_gaps, axis=0)
    spacing_jitter = float((np.max(line_medians) - np.min(line_medians)) / (2.0 * max(1.0, unit)))

    middle = rows[:, 2]
    if len(xs) >= 2 and xs[-1] > xs[0]:
        slope_rad_tan, intercept = np.polyfit(xs, middle, 1)
        fit = slope_rad_tan * xs + intercept
        wobble = float(np.std(middle - fit))
        slope = math.degrees(math.atan(float(slope_rad_tan)))
    else:
        wobble = 0.0
        slope = 0.0

    edge = max(1, len(xs) // 8)
    left_gap = float(np.median(all_gaps[:edge, 0]))
    right_gap = float(np.median(all_gaps[-edge:, 0]))
    top_drift = 1.0 + (right_gap - left_gap) / max(1.0, unit)

    notehead_scale = _measure_notehead_scale(ink, unit, pen)
    return HandStyle(
        unit=unit,
        pen=float(pen),
        wobble=wobble,
        spacing_jitter=spacing_jitter,
        slope=slope,
        top_drift=top_drift,
        notehead_scale=notehead_scale,
    )


def vary(style: HandStyle, rng: np.random.Generator) -> HandStyle:
    """Draws each style parameter within ±25% of style, and slope within ±3 degrees."""
    return HandStyle(
        unit=float(style.unit * rng.uniform(0.75, 1.25)),
        pen=max(1.0, float(style.pen * rng.uniform(0.75, 1.25))),
        wobble=float(style.wobble * rng.uniform(0.75, 1.25)),
        spacing_jitter=float(style.spacing_jitter * rng.uniform(0.75, 1.25)),
        slope=float(style.slope + rng.uniform(-3.0, 3.0)),
        top_drift=float(style.top_drift * rng.uniform(0.75, 1.25)),
        notehead_scale=float(style.notehead_scale * rng.uniform(0.75, 1.25)),
    )


def _erase_printed_staff_lines(
    scaled_gray: NDArray, unit: float, line_top: float, line_bottom: float
) -> tuple[NDArray, int, int]:
    """
    Finds the printed horizontal staff lines with a horizontal opening, measures their horizontal
    extent [left, right], and erases them where no vertical/diagonal symbol stroke crosses them.
    Returns (symbol_ink_mask_uint8_0_255, staff_left, staff_right).
    """
    h, w = scaled_gray.shape
    ink = (scaled_gray < 210).astype(np.uint8)
    open_len = max(15, round(2.0 * unit))
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, open_len), np.uint8))

    # Restrict horizontal line candidates to the staff band so beams/hairpins outside stay intact
    band_top = max(0, int(math.floor(line_top - 0.6 * unit)))
    band_bot = min(h, int(math.ceil(line_bottom + 0.6 * unit)))
    staff_horiz = np.zeros_like(horiz)
    staff_horiz[band_top:band_bot, :] = horiz[band_top:band_bot, :]

    cols = np.flatnonzero(staff_horiz.any(axis=0))
    if len(cols) >= 2:
        left, right = int(cols[0]), int(cols[-1])
    else:
        left = min(w - 2, max(0, round(1.5 * unit)))
        right = max(left + 1, w - max(1, round(0.5 * unit)))

    # Keep pixels where ink exists just above OR just below the thin printed staff line. Only
    # dark ink counts: the grey halo of a stem scaled up would keep a bead of line beside it
    line_half = max(2, round(0.18 * unit))
    CheckShift = line_half + 1
    dark = (scaled_gray < 128).astype(np.uint8)  # noqa: PLR2004 - half ink
    above = np.zeros_like(dark)
    below = np.zeros_like(dark)
    above[CheckShift:, :] = dark[:-CheckShift, :]
    below[:-CheckShift, :] = dark[CheckShift:, :]
    crossing = (above > 0) | (below > 0)

    erase = (staff_horiz > 0) & (~crossing)
    symbol_ink = (255 - scaled_gray).copy()
    symbol_ink[erase] = 0
    # Clean faint anti-aliased fringes left along erased lines
    symbol_ink[symbol_ink < 28] = 0
    return symbol_ink, left, right


def _sharpen(symbol_ink: NDArray) -> NDArray:
    """
    Steepens the soft edges which scaling a printed crop up leaves: a stroke keeps its width at
    half ink and becomes solid, as a pen draws it, instead of a grey blur that thinning greys out.
    """
    sharp = (symbol_ink.astype(np.int32) - 128) * 4 + 128
    return np.clip(sharp, 0, 255).astype(np.uint8)


def _printed_pen(symbol_ink: NDArray, unit: float) -> float:
    """
    The width of the printed stems: the median width, at half ink, of the vertical strokes at
    least one and a half spaces long. 0.13 of a space when the crop has none.
    """
    strong = (symbol_ink >= 128).astype(np.uint8)  # noqa: PLR2004 - half ink
    stems = cv2.morphologyEx(strong, cv2.MORPH_OPEN, np.ones((max(3, round(1.5 * unit)), 1)))
    widths: list[int] = []
    for row in stems[:: max(1, round(unit / 8))]:
        xs = np.flatnonzero(row)
        if len(xs):
            widths.extend(len(run) for run in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1))
    if not widths:
        return max(1.0, 0.13 * unit)
    return max(1.0, float(np.median(widths)))


def _adjust_stroke_thickness(
    symbol_ink: NDArray, unit: float, printed_pen: float, target_pen: float
) -> NDArray:
    """Grows or thins the strokes by the difference between the target and the printed pen."""
    diff = int(round(target_pen - printed_pen))
    if diff == 0:
        return symbol_ink
    radius = min(abs(diff), max(1, round(0.25 * unit)))
    ksize = radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if diff > 0:
        return cv2.dilate(symbol_ink, kernel, iterations=1)
    return cv2.erode(symbol_ink, kernel, iterations=1)


def _ledger_mask(symbol_ink: NDArray, unit: float, line_top: float, line_bottom: float) -> NDArray:
    """
    The printed ledger lines (255, else 0): long horizontal strokes a whole number of spaces
    above the top line or below the bottom line. A notehead is narrower than the opening, so
    only the stretch of a head which its ledger crosses is taken with the ledger.
    """
    h = symbol_ink.shape[0]
    strong = (symbol_ink >= 128).astype(np.uint8)  # noqa: PLR2004 - half ink
    long = cv2.morphologyEx(strong, cv2.MORPH_OPEN, np.ones((1, max(3, round(1.6 * unit)))))
    near = np.zeros(h, dtype=bool)
    for k in range(1, int(h / unit) + 2):
        for y in (line_top - k * unit, line_bottom + k * unit):
            a = max(0, int(math.floor(y - 0.25 * unit)))
            b = min(h, int(math.ceil(y + 0.25 * unit)) + 1)
            if a < b:
                near[a:b] = True
    mask = (long > 0) & near[:, None]
    return (mask * 255).astype(np.uint8)


def _printed_line_count(crop: NDArray, info: dict[str, Any]) -> int:
    """The number of long lines printed from the crop's top staff line to its bottom one."""
    unit = float(info["staff_space"])
    top, bottom = float(info["lines"][0]), float(info["lines"][1])
    # Any ink, as _erase_printed_staff_lines takes it: a thin line rasterised across two pixel
    # rows is light grey in both
    ink = (crop < 210).astype(np.uint8)  # noqa: PLR2004
    long = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(3, round(4 * unit)))))
    y0 = max(0, int(math.floor(top - 0.5 * unit)))
    y1 = min(crop.shape[0], int(math.ceil(bottom + 0.5 * unit)) + 1)
    coverage = long[y0:y1].sum(axis=1)
    if len(coverage) == 0 or coverage.max() == 0:
        return 0
    rows = coverage >= 0.5 * coverage.max()
    return int(rows[0]) + int(np.count_nonzero(rows[1:] & ~rows[:-1]))


def _scale_noteheads(
    symbol_ink: NDArray,
    boxes: list[tuple[str, Box]],
    unit: float,
    notehead_scale: float,
) -> list[tuple[str, Box]]:
    updated: list[tuple[str, Box]] = []
    h, w = symbol_ink.shape
    target_w = max(2.0, notehead_scale * unit)
    for kind, (x0, y0, x1, y1) in boxes:
        bw = x1 - x0
        bh = y1 - y0
        if not kind.startswith("notehead-") or bw <= 1 or bh <= 1:
            updated.append((kind, (x0, y0, x1, y1)))
            continue
        ratio = np.clip(target_w / bw, 0.65, 1.65)
        if abs(ratio - 1.0) < 0.05:
            updated.append((kind, (x0, y0, x1, y1)))
            continue
        ix0 = max(0, int(math.floor(x0)))
        iy0 = max(0, int(math.floor(y0)))
        ix1 = min(w, int(math.ceil(x1)))
        iy1 = min(h, int(math.ceil(y1)))
        if ix1 <= ix0 + 1 or iy1 <= iy0 + 1:
            updated.append((kind, (x0, y0, x1, y1)))
            continue
        patch = symbol_ink[iy0:iy1, ix0:ix1].copy()
        symbol_ink[iy0:iy1, ix0:ix1] = 0
        nw = max(2, int(round((ix1 - ix0) * float(ratio))))
        # Keep vertical height close to a single staff space so adjacent step identity stays crisp
        v_ratio = float(np.clip(1.0 + 0.35 * (float(ratio) - 1.0), 0.75, 1.25))
        nh = max(2, int(round((iy1 - iy0) * v_ratio)))
        resized = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LINEAR)

        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        px0 = int(round(cx - nw / 2.0))
        py0 = int(round(cy - nh / 2.0))
        sx0 = max(0, -px0)
        sy0 = max(0, -py0)
        dx0 = max(0, px0)
        dy0 = max(0, py0)
        copy_w = min(nw - sx0, w - dx0)
        copy_h = min(nh - sy0, h - dy0)
        if copy_w > 0 and copy_h > 0:
            roi = symbol_ink[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w]
            np.maximum(roi, resized[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w], out=roi)
        new_box: Box = (cx - nw / 2.0, cy - nh / 2.0, cx + nw / 2.0, cy + nh / 2.0)
        updated.append((kind, new_box))
    return updated


@dataclass
class HandDrawing:
    """
    A printed staff redrawn by hand, in two gray layers of the same size: lines holds the staff
    and ledger lines, symbols everything else. boxes are the symbols' boxes on the drawing.
    """

    lines: NDArray
    symbols: NDArray
    boxes: list[tuple[str, Box]]

    def picture(self, symbols: NDArray | None = None) -> NDArray:
        """The drawing, or its lines under other symbols (such as swapped ones)."""
        return np.minimum(self.lines, self.symbols if symbols is None else symbols)


def handwrite(
    crop: NDArray,
    info: dict[str, Any],
    style: HandStyle,
    rng: np.random.Generator,
) -> tuple[NDArray, list[tuple[str, Box]]]:
    """
    Redraws a printed Verovio crop and its crop_info in the given HandStyle.
    Returns (handwritten_gray_on_white, moved_symbol_boxes).
    """
    drawing = draw_by_hand(crop, info, style, rng)
    return drawing.picture(), drawing.boxes


def draw_by_hand(
    crop: NDArray,
    info: dict[str, Any],
    style: HandStyle,
    rng: np.random.Generator,
) -> HandDrawing:
    """
    Redraws a printed Verovio crop and its crop_info in the given HandStyle, in layers. Raises
    NotFiveLines if the crop doesn't print one staff of five lines (a grand staff prints ten).
    """
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    printed = _printed_line_count(crop, info)
    if printed != 5:  # noqa: PLR2004
        raise NotFiveLines(f"The printed staff has {printed} lines, not 5")

    printed_unit = float(info["staff_space"])
    scale = style.unit / printed_unit
    scaled_w = max(4, int(round(crop.shape[1] * scale)))
    scaled_h = max(4, int(round(crop.shape[0] * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    scaled = cv2.resize(crop, (scaled_w, scaled_h), interpolation=interp)

    # Pad top/bottom white margin when slope or drift would push lines near the edge
    tilt_shift = abs(math.tan(math.radians(style.slope))) * scaled_w
    drift_shift = abs(style.top_drift - 1.0) * style.unit + abs(style.wobble) * 2.0
    pad_y = int(math.ceil(tilt_shift + drift_shift + 2.0 * style.unit))
    padded = np.full((scaled_h + 2 * pad_y, scaled_w), 255, dtype=np.uint8)
    padded[pad_y : pad_y + scaled_h, :] = scaled

    line_top = float(info["lines"][0]) * scale + pad_y
    line_bottom = float(info["lines"][1]) * scale + pad_y
    printed_lines = np.linspace(line_top, line_bottom, 5)

    # Step 2: erase printed staff lines where no symbol overlaps
    symbol_ink, staff_left, staff_right = _erase_printed_staff_lines(
        padded, style.unit, line_top, line_bottom
    )
    symbol_ink = _sharpen(symbol_ink)

    # Step 3: draw five hand-drawn lines centered vertically around the printed staff centre
    canvas_h, canvas_w = padded.shape
    lines_canvas = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)
    mid_x = 0.5 * (staff_left + staff_right)
    tilt = math.tan(math.radians(style.slope))
    top_at_left = line_top - tilt * (mid_x - staff_left)
    lines_fn = draw_hand_staff(
        lines_canvas,
        top=top_at_left,
        left=staff_left,
        right=staff_right,
        unit=style.unit,
        wobble=style.wobble,
        slope=style.slope,
        rng=rng,
        gaps=False,
        top_drift=style.top_drift,
        pen=max(1, int(round(style.pen))),
        spacing_jitter=style.spacing_jitter,
    )

    # Step 4: piecewise-linear vertical displacement field so every line and space maps strictly
    # onto its corresponding drawn line and space at each x
    drawn_at_x = np.zeros((canvas_w, 5), dtype=np.float32)
    for x in range(canvas_w):
        clamped_x = float(min(max(x, staff_left), staff_right))
        ys = lines_fn(clamped_x)
        # Keep strictly increasing order even under extreme jitter
        for k in range(1, 5):
            ys[k] = max(ys[k - 1] + 1.0, ys[k])
        drawn_at_x[x] = ys

    map_x = np.broadcast_to(
        np.arange(canvas_w, dtype=np.float32)[None, :], (canvas_h, canvas_w)
    ).copy()
    map_y = np.empty((canvas_h, canvas_w), dtype=np.float32)
    y_coords = np.arange(canvas_h, dtype=np.float64)
    p_lines = printed_lines.astype(np.float64)
    for x in range(canvas_w):
        d_lines = drawn_at_x[x].astype(np.float64)
        src_y = np.interp(y_coords, d_lines, p_lines)
        above_mask = y_coords < d_lines[0]
        below_mask = y_coords > d_lines[4]
        src_y[above_mask] = p_lines[0] + (y_coords[above_mask] - d_lines[0])
        src_y[below_mask] = p_lines[4] + (y_coords[below_mask] - d_lines[4])
        map_y[:, x] = src_y.astype(np.float32)

    printed_pen = _printed_pen(symbol_ink, style.unit)
    ledgers = _ledger_mask(symbol_ink, style.unit, line_top, line_bottom)
    warped_symbols, warped_ledgers = (
        cv2.remap(
            layer,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        for layer in (symbol_ink, ledgers)
    )

    def forward_y(x_val: float, y_old: float) -> float:
        xi = int(min(max(round(x_val), 0), canvas_w - 1))
        d_lines = drawn_at_x[xi].astype(np.float64)
        if y_old < p_lines[0]:
            return float(d_lines[0] + (y_old - p_lines[0]))
        if y_old > p_lines[4]:
            return float(d_lines[4] + (y_old - p_lines[4]))
        return float(np.interp(y_old, p_lines, d_lines))

    moved_boxes: list[tuple[str, Box]] = []
    for raw_kind, raw_box in info.get("symbols", []):
        sx0 = float(raw_box[0]) * scale
        sy0 = float(raw_box[1]) * scale + pad_y
        sx1 = float(raw_box[2]) * scale
        sy1 = float(raw_box[3]) * scale + pad_y
        xm = 0.5 * (sx0 + sx1)
        moved_boxes.append((str(raw_kind), (sx0, forward_y(xm, sy0), sx1, forward_y(xm, sy1))))

    # Step 5: grow or shrink strokes from the printed pen to style.pen
    warped_symbols = _adjust_stroke_thickness(warped_symbols, style.unit, printed_pen, style.pen)

    # Step 6: the ledger lines' ink goes on the line layer, with the staff, before the noteheads
    # are scaled, so that a ledger runs on through its head. The mask is widened by what the pen
    # grew, and a pixel for the anti-aliased edge
    grow = max(0, int(round(style.pen - printed_pen))) // 2 + 1
    near_ledger = cv2.dilate(
        (warped_ledgers >= 128).astype(np.uint8),  # noqa: PLR2004
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)),
    ).astype(bool)
    ledger_ink = np.where(near_ledger, warped_symbols, 0)
    warped_symbols = np.where(near_ledger, 0, warped_symbols).astype(np.uint8)

    # Step 7: scale noteheads to style.notehead_scale around their centres
    moved_boxes = _scale_noteheads(warped_symbols, moved_boxes, style.unit, style.notehead_scale)

    lines = np.minimum(lines_canvas, 255 - ledger_ink).astype(np.uint8)
    return HandDrawing(
        lines=lines, symbols=(255 - warped_symbols).astype(np.uint8), boxes=moved_boxes
    )
