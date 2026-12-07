import unittest
from unittest import mock

import cv2
import numpy as np

from homr.handwritten import staves as staves_module
from homr.handwritten.staves import (
    _JOIN_GAP,
    _TRACE_STEP,
    _join,
    _Line,
    _slope,
    find_staves,
)
from training.handwritten.hand import Lines, draw_hand_staff

UNIT = 20
PEN = 3


def _page(width: int = 900, height: int = 400) -> np.ndarray:
    return np.full((height, width), 255, np.uint8)


def _join_reference(pieces: list[_Line], width: int, pen: int) -> list[_Line]:
    """The first, slow _join, kept to pin the output of the fast one."""
    lines = sorted(pieces, key=lambda p: p.left)
    longest_gap = _JOIN_GAP * width
    joined = True
    while joined:
        joined = False
        best: tuple[float, int, int] | None = None
        for i, a in enumerate(lines):
            for j, b in enumerate(lines):
                gap = b.left - a.right
                if i == j or not -2 * _TRACE_STEP <= gap <= longest_gap:
                    continue
                expected = a.ys[-1] + _slope(a, at_end=True) * max(gap, 0)
                miss = min(abs(expected - b.ys[0]), abs(a.ys[-1] - b.ys[0]))
                if miss <= 3 * pen and (best is None or gap + miss < best[0]):
                    best = (gap + miss, i, j)
        if best is not None:
            _, i, j = best
            a, b = lines[i], lines[j]
            keep = b.xs > a.right
            merged = _Line(np.concatenate([a.xs, b.xs[keep]]), np.concatenate([a.ys, b.ys[keep]]))
            lines = [line for k, line in enumerate(lines) if k not in (i, j)] + [merged]
            lines.sort(key=lambda p: p.left)
            joined = True
    return lines


def _random_pieces(seed: int, width: int, whole: bool) -> list[_Line]:
    """
    Pieces of several wavy, sloped lines cut at random places, some cuts overlapping a little,
    some ends bent, some neighbouring lines close enough to be mistaken for each other. With
    whole numbers for the heights, many candidates tie on gap + miss.
    """
    rng = np.random.default_rng(seed)
    pieces = []
    for line in range(int(rng.integers(3, 9))):
        base = 30.0 + 22 * line + float(rng.uniform(-3, 3))
        slope = float(rng.uniform(-0.05, 0.05))
        wobble = float(rng.uniform(0, 3))
        x = float(rng.integers(0, 40))
        while x < width - 12:
            end = min(width, x + float(rng.integers(20, 400)))
            xs = np.arange(x, end, _TRACE_STEP, dtype=float)
            if len(xs) >= 2:  # noqa: PLR2004
                ys = base + slope * xs + wobble * np.sin(xs / 37 + line)
                if rng.random() < 0.3:  # the end bends into the notehead that cut it
                    ys[-2:] += rng.uniform(-5, 0, size=2)
                ys += rng.uniform(-1, 1, size=len(xs))
                pieces.append(_Line(xs, np.round(ys) if whole else ys))
            x = end + float(rng.integers(-10, 30))
    rng.shuffle(pieces)
    return pieces


def _same(test: unittest.TestCase, got: list[_Line], expected: list[_Line], label: str) -> None:
    test.assertEqual(len(got), len(expected), label)
    for one, other in zip(got, expected, strict=True):
        test.assertTrue(np.array_equal(one.xs, other.xs), label)
        test.assertTrue(np.array_equal(one.ys, other.ys), label)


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

    def test_join_gives_what_the_first_join_gave(self) -> None:
        merged = 0
        for seed in range(24):
            pieces = _random_pieces(seed, width=900 + 60 * seed, whole=seed % 2 == 0)
            args = (900 + 60 * seed, 3)
            got = _join(list(pieces), *args)
            _same(self, got, _join_reference(list(pieces), *args), f"seed {seed}")
            merged += len(pieces) - len(got)
        self.assertGreater(merged, 40)  # the comparison did have merges to compare

    def test_join_of_nothing_and_of_one_piece(self) -> None:
        self.assertEqual(_join([], 900, 3), [])
        one = _Line(np.arange(0, 100, 4, dtype=float), np.full(25, 50.0))
        _same(self, _join([one], 900, 3), [one], "one")

    def test_find_staves_is_the_same_with_the_first_join(self) -> None:
        pages = []
        rng = np.random.default_rng(11)
        page = _page(height=500)
        for top in (40, 40 + 11 * UNIT):
            draw_hand_staff(page, top, 60, 840, UNIT, wobble=2, slope=2, rng=rng, gaps=True)
        page[rng.random(page.shape) < 0.004] = 0
        pages.append(page)
        page = _page(width=1800, height=700)
        lines = draw_hand_staff(
            page, 200, 60, 1700, 70, wobble=2, slope=0, rng=np.random.default_rng(6), pen=5
        )
        for k, x in ((4, 840), (3, 1200), (2, 500), (1, 300), (0, 1500)):
            cv2.ellipse(page, (x, int(lines(x)[k]) - 6), (50, 30), -15, 0, 360, 0, -1)
        pages.append(page)
        for number, page in enumerate(pages):
            found = find_staves(page)
            with mock.patch.object(staves_module, "_join", _join_reference):
                expected = find_staves(page)
            self.assertEqual(len(found), len(expected), f"page {number}")
            for one, other in zip(found, expected, strict=True):
                self.assertEqual(len(one.grid), len(other.grid))
                for p, q in zip(one.grid, other.grid, strict=True):
                    self.assertEqual((p.x, list(p.y)), (q.x, list(q.y)))

    def test_a_blank_page_has_no_staves(self) -> None:
        self.assertEqual(find_staves(_page()), [])
