import unittest

import cv2
import numpy as np

from homr.handwritten.layout import arrange
from homr.model import Staff, StaffPoint

UNIT = 20


def _staff(left: int, right: int, top: int) -> Staff:
    ys = [top + UNIT * k for k in range(5)]
    return Staff(
        [StaffPoint(float(x), [float(y) for y in ys], 0.0) for x in range(left, right + 1, UNIT)]
    )


def _page(width: int = 1000, height: int = 800) -> np.ndarray:
    return np.full((height, width), 255, np.uint8)


class TestHandwrittenLayout(unittest.TestCase):
    def test_staves_joined_at_the_left_are_one_system(self) -> None:
        page = _page()
        upper, lower = _staff(50, 900, 100), _staff(50, 900, 100 + 4 * UNIT + 5 * UNIT)
        cv2.line(page, (52, 100), (52, int(lower.max_y)), 0, 3)
        blocks = arrange([upper, lower], page)
        self.assertEqual(len(blocks), 1)
        self.assertEqual([len(system.staffs) for system in blocks[0]], [2])
        self.assertTrue(upper.is_grandstaff and lower.is_grandstaff)

    def test_separate_staves_are_separate_systems(self) -> None:
        upper, lower = _staff(50, 900, 100), _staff(50, 900, 100 + 4 * UNIT + 5 * UNIT)
        blocks = arrange([upper, lower], _page())
        self.assertEqual(len(blocks), 1)
        self.assertEqual([len(system.staffs) for system in blocks[0]], [1, 1])
        self.assertFalse(upper.is_grandstaff)

    def test_blocks_side_by_side_read_left_to_right(self) -> None:
        gap = 4 * UNIT + 5 * UNIT
        right = [_staff(600, 950, 100), _staff(600, 950, 100 + gap)]
        left = [_staff(50, 400, 100), _staff(50, 400, 100 + gap)]
        blocks = arrange(right + left, _page())
        self.assertEqual(len(blocks), 2)
        self.assertEqual([s.min_x for system in blocks[0] for s in system.staffs], [50, 50])
        self.assertEqual([s.min_x for system in blocks[1] for s in system.staffs], [600, 600])

    def test_blocks_one_above_another_read_top_to_bottom(self) -> None:
        lower = _staff(50, 600, 50 + 4 * UNIT + 10 * UNIT)
        upper = _staff(300, 900, 50)
        blocks = arrange([lower, upper], _page())
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0][0].staffs[0].min_x, 300)
        self.assertEqual(blocks[1][0].staffs[0].min_x, 50)

    def test_no_staves_give_no_blocks(self) -> None:
        self.assertEqual(arrange([], _page()), [])
