import unittest

import cv2
import numpy as np

from homr.clef_lines import add_clefs_to_staffs, c_clef_line, fix_c_clef
from homr.model import Staff, StaffPoint
from homr.transformer.vocabulary import EncodedSymbol

UNIT = 10.0
BOTTOM = 140.0  # lines at 100, 110, 120, 130, 140


def _staff() -> Staff:
    return Staff(
        [
            StaffPoint(x, [BOTTOM - UNIT * k for k in range(4, -1, -1)], 0.0)
            for x in range(50, 800, 10)
        ]
    )


def _mask(*boxes: tuple[float, float, float, float]) -> np.ndarray:
    """The clefs-and-keys mask with a filled box for each (centre x, centre y, width, height)."""
    mask = np.zeros((300, 900), np.uint8)
    for cx, cy, width, height in boxes:
        top_left = (round(cx - width / 2), round(cy - height / 2))
        bottom_right = (round(cx + width / 2), round(cy + height / 2))
        cv2.rectangle(mask, top_left, bottom_right, 255, thickness=-1)
    return mask


def _note(pitch: str, lift: str) -> EncodedSymbol:
    return EncodedSymbol("note_4", pitch, lift, "_", "_", "upper")


class TestClefLines(unittest.TestCase):
    def test_tenor_clef_is_found_on_the_fourth_line(self) -> None:
        staff = _staff()
        # A tenor clef: C on the 4th line from the bottom (y=110), about as tall as the staff
        add_clefs_to_staffs([staff], _mask((70, BOTTOM - 3 * UNIT, 25, 42), (110, 115, 12, 28)))
        self.assertEqual(c_clef_line(staff), 4)

    def test_alto_clef_is_found_on_the_middle_line(self) -> None:
        staff = _staff()
        add_clefs_to_staffs([staff], _mask((70, BOTTOM - 2 * UNIT, 25, 42)))
        self.assertEqual(c_clef_line(staff), 3)

    def test_small_or_wide_boxes_are_not_taken_for_a_clef(self) -> None:
        staff = _staff()
        add_clefs_to_staffs([staff], _mask((70, 120, 12, 28), (160, 120, 80, 42)))
        self.assertIsNone(c_clef_line(staff))

    def test_a_box_between_two_lines_is_not_trusted(self) -> None:
        staff = _staff()
        add_clefs_to_staffs([staff], _mask((70, 115, 25, 42)))
        self.assertIsNone(c_clef_line(staff))

    def test_a_clef_in_pieces_is_put_back_together(self) -> None:
        # A tenor clef the segmentation found as two bars and a curl with small gaps between
        staff = _staff()
        add_clefs_to_staffs(
            [staff], _mask((62, 110, 4, 42), (68, 110, 4, 42), (76, 100, 10, 16), (76, 121, 10, 16))
        )
        self.assertEqual(c_clef_line(staff), 4)

    def test_alto_reading_of_a_tenor_staff_is_moved_down_a_third(self) -> None:
        # D major. Read with an alto clef: F#4 (key), C#4 (key), G#4 (printed), F4 natural (printed)
        read = [
            EncodedSymbol("clef_C3", "_", "_", "_", "_", "upper"),
            EncodedSymbol("keySignature_2"),
            _note("F4", "#"),
            _note("C4", "#"),
            _note("G4", "#"),
            _note("F4", "N"),
            EncodedSymbol("barline"),
        ]
        fixed = fix_c_clef(read, 4)
        self.assertEqual(fixed[0].rhythm, "clef_C4")
        # D4 and A3 take the key's accidentals (none and none), printed ones stay
        self.assertEqual(
            [(s.pitch, s.lift) for s in fixed[2:6]],
            [("D4", "_"), ("A3", "_"), ("E4", "#"), ("D4", "N")],
        )
        self.assertEqual(fixed[1].rhythm, "keySignature_2")
        self.assertEqual(fixed[6].rhythm, "barline")

    def test_key_sharps_are_given_to_the_new_letters(self) -> None:
        # D major, read with a tenor clef but it is an alto clef: A3 becomes C#4
        read = [
            EncodedSymbol("clef_C4", "_", "_", "_", "_", "upper"),
            EncodedSymbol("keySignature_2"),
            _note("A3", "_"),
        ]
        fixed = fix_c_clef(read, 3)
        self.assertEqual((fixed[2].pitch, fixed[2].lift), ("C4", "#"))

    def test_nothing_changes_when_the_line_agrees_or_the_clef_is_not_a_c_clef(self) -> None:
        alto = [EncodedSymbol("clef_C3", "_", "_", "_", "_", "upper"), _note("F4", "_")]
        self.assertEqual(fix_c_clef(alto, 3), alto)
        treble = [EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"), _note("F4", "_")]
        self.assertEqual(fix_c_clef(treble, 4), treble)

    def test_notes_after_a_later_clef_are_left_alone(self) -> None:
        read = [
            EncodedSymbol("clef_C3", "_", "_", "_", "_", "upper"),
            _note("C4", "_"),
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            _note("C4", "_"),
        ]
        fixed = fix_c_clef(read, 4)
        self.assertEqual(fixed[1].pitch, "A3")
        self.assertEqual(fixed[3].pitch, "C4")
