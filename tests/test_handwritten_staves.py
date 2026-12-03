import math
import unittest
from collections.abc import Callable

import cv2
import numpy as np

from homr.handwritten.staves import _join, _Line, find_staves

UNIT = 20
PEN = 3

Lines = Callable[[float], list[float]]


def draw_hand_staff(  # noqa: PLR0913
    image: np.ndarray,
    top: float,
    left: int,
    right: int,
    unit: float,
    wobble: float,
    slope: float,
    rng: np.random.Generator,
    gaps: bool = False,
    top_drift: float = 1.0,
    pen: int = PEN,
) -> Lines:
    """Draws five hand-drawn staff lines: a sine wobble, a slope in degrees, spacing varying by up
    to 20 %, and with top_drift the top line's gap growing from one unit to top_drift units from
    left to right. Returns the y of the five drawn lines at an x, top to bottom."""
    spacing = unit * (1 + rng.uniform(-0.2, 0.2, size=4))
    offsets = np.concatenate([[0.0], np.cumsum(spacing)])
    phases = rng.uniform(0, 2 * math.pi, size=5)
    tilt = math.tan(math.radians(slope))

    def lines(x: float) -> list[float]:
        along = (x - left) / (right - left)
        result = []
        for k in range(5):
            base = offsets[k] - (unit * (top_drift - 1) * along if k == 0 else 0.0)
            y = (
                top
                + base
                + tilt * (x - left)
                + wobble * math.sin(2 * math.pi * x / 180 + phases[k])
            )
            result.append(y)
        return result

    for k in range(5):
        xs = np.arange(left, right + 1, 2)
        points = np.array([[x, lines(x)[k]] for x in xs], dtype=np.int32)
        if not gaps:
            cv2.polylines(image, [points], False, 0, pen)
            continue
        i = 0
        while i < len(points) - 1:
            dash = int(rng.integers(8, 31))  # 15-60 px of ink, as xs step by 2
            cv2.polylines(image, [points[i : i + dash]], False, 0, PEN)
            i += dash + max(1, int(dash * 0.25))  # gaps make up about 20 % of the line
    return lines


def _page(width: int = 900, height: int = 400) -> np.ndarray:
    return np.full((height, width), 255, np.uint8)


class TestHandwrittenStaves(unittest.TestCase):
    def assertFollows(
        self, staff_points: list, lines: Lines, tolerance: float
    ) -> None:  # noqa: N802
        for point in staff_points:
            for found, drawn in zip(point.y, lines(point.x), strict=True):
                self.assertLess(abs(found - drawn), tolerance, f"at x={point.x:.0f}")

    def test_one_wavy_sloped_staff_is_found(self) -> None:
        page = _page()
        lines = draw_hand_staff(
            page, 150, 60, 840, UNIT, wobble=3, slope=4, rng=np.random.default_rng(1)
        )
        staves = find_staves(page)
        self.assertEqual(len(staves), 1)
        self.assertTrue(all(len(p.y) == 5 for p in staves[0].grid))
        self.assertFollows(staves[0].grid, lines, 0.25 * UNIT)

    def test_three_staves_are_found_top_to_bottom(self) -> None:
        page = _page(height=700)
        rng = np.random.default_rng(2)
        for top in (60, 60 + 12 * UNIT, 60 + 24 * UNIT):
            draw_hand_staff(page, top, 60, 840, UNIT, wobble=2, slope=1, rng=rng)
        staves = find_staves(page)
        self.assertEqual(len(staves), 3)
        tops = [s.min_y for s in staves]
        self.assertEqual(tops, sorted(tops))

    def test_broken_lines_are_joined(self) -> None:
        page = _page()
        rng = np.random.default_rng(3)
        lines = draw_hand_staff(page, 150, 60, 840, UNIT, wobble=2, slope=2, rng=rng, gaps=True)
        noise = rng.random(page.shape) < 0.003
        page[noise] = 0
        staves = find_staves(page)
        self.assertEqual(len(staves), 1)
        self.assertGreaterEqual(staves[0].max_x - staves[0].min_x, 0.9 * (840 - 60))
        self.assertFollows(staves[0].grid, lines, 0.3 * UNIT)

    def test_a_drifting_top_line_stays_in_its_staff(self) -> None:
        page = _page()
        lines = draw_hand_staff(
            page,
            150,
            60,
            840,
            UNIT,
            wobble=2,
            slope=-3,
            rng=np.random.default_rng(4),
            top_drift=2.0,
        )
        staves = find_staves(page)
        self.assertEqual(len(staves), 1)
        self.assertFollows(staves[0].grid, lines, 0.3 * UNIT)

    def test_beams_and_ledger_lines_are_not_staff_lines(self) -> None:
        page = _page()
        lines = draw_hand_staff(
            page, 150, 60, 840, UNIT, wobble=2, slope=0, rng=np.random.default_rng(5)
        )
        for x in (200, 420, 640):  # beams above the staff, half a unit thick
            cv2.rectangle(page, (x, 100), (x + 4 * UNIT, 100 + UNIT // 2), 0, -1)
        for x in (150, 350, 550):  # ledger lines below the staff
            y = int(lines(x)[4] + 2 * UNIT)
            cv2.line(page, (x - 15, y), (x + 15, y), 0, PEN)
        cv2.ellipse(page, (470, 300), (120, 25), 0, 200, 340, 0, PEN)  # a long tie under the staff
        staves = find_staves(page)
        self.assertEqual(len(staves), 1)
        self.assertFollows(staves[0].grid, lines, 0.25 * UNIT)

    def test_lines_cut_by_big_noteheads_are_joined(self) -> None:
        # Bajun's first sketch, at its size: lines 70 px apart drawn with a 5 px pen, and big
        # scribbled noteheads sitting on the lines, tilted like a quick pen
        unit = 70
        page = _page(width=1800, height=700)
        lines = draw_hand_staff(
            page, 200, 60, 1700, unit, wobble=2, slope=0, rng=np.random.default_rng(6), pen=5
        )
        for k, x in ((4, 840), (3, 1200), (2, 500)):
            y = int(lines(x)[k]) - 6
            cv2.ellipse(page, (x, y), (50, 30), -15, 0, 360, 0, -1)
        staves = find_staves(page)
        self.assertEqual(len(staves), 1)
        self.assertFollows(staves[0].grid, lines, 0.3 * unit)

    def test_a_line_whose_end_bends_into_a_notehead_is_joined(self) -> None:
        # Measured on Bajun's first sketch: the bottom line, cut by a notehead from x 802 to 881,
        # bends 4 px up into the notehead's edge just before the cut
        xs = np.arange(70, 803, 4, dtype=float)
        ys = np.full(len(xs), 472.0)
        ys[-2:] = [469.0, 468.0]
        before = _Line(xs, ys)
        after = _Line(np.arange(881, 1682, 4, dtype=float), np.full(201, 474.0))
        joined = _join([before, after], width=1830, pen=5)
        self.assertEqual(len(joined), 1)
        self.assertEqual((joined[0].left, joined[0].right), (70.0, 1681.0))

    def test_a_blank_page_has_no_staves(self) -> None:
        self.assertEqual(find_staves(_page()), [])
