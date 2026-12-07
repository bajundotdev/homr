import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.handwritten.stems import has_stem, head_filled, is_slip
from training.handwritten.hand import draw_hand_staff

UNIT = 20


def _page() -> np.ndarray:
    return np.full((400, 600), 255, np.uint8)


def _head(page: np.ndarray, x: int, y: int, filled: bool = True) -> None:
    cv2.ellipse(page, (x, y), (UNIT * 6 // 10, UNIT // 2), -20, 0, 360, 0, -1 if filled else 3)


def _stem(page: np.ndarray, x: int, y: int) -> None:
    cv2.line(page, (x + UNIT // 2, y), (x + UNIT // 2, y - 3 * UNIT), 0, 3)


class TestStems(unittest.TestCase):
    def test_a_stemmed_head_has_a_stem(self) -> None:
        page = _page()
        _head(page, 200, 200)
        _stem(page, 200, 200)
        self.assertIs(has_stem(page, 200, 200, UNIT), True)

    def test_a_bare_head_has_no_stem(self) -> None:
        page = _page()
        _head(page, 200, 200)
        self.assertIs(has_stem(page, 200, 200, UNIT), False)

    def test_a_neighbours_stem_is_not_this_notes(self) -> None:
        page = _page()
        _head(page, 200, 200)
        _head(page, 200 + 3 * UNIT, 200)
        _stem(page, 200 + 3 * UNIT, 200)
        self.assertIs(has_stem(page, 200, 200, UNIT), False)

    def test_staff_lines_are_not_stems(self) -> None:
        page = _page()
        lines = draw_hand_staff(
            page, 160, 20, 580, UNIT, wobble=0, slope=0, rng=np.random.default_rng(1)
        )
        _head(page, 300, int(lines(300)[2]))
        self.assertIs(has_stem(page, 300, float(lines(300)[2]), UNIT), False)

    def test_a_slanted_stem_is_found(self) -> None:
        # Hand-drawn stems lean: no single column holds a long run of this one
        page = _page()
        _head(page, 200, 200)
        cv2.line(page, (200 + 10, 200), (200 + 35, 200 - 3 * UNIT), 0, 3)
        self.assertIs(has_stem(page, 200, 200, UNIT), True)

    def test_a_stem_is_found_when_the_head_is_placed_a_unit_off(self) -> None:
        # The reader's head position can be a unit or more left of the drawn head
        page = _page()
        _head(page, 200 + UNIT, 200)
        _stem(page, 200 + UNIT, 200)
        self.assertIs(has_stem(page, 200, 200, UNIT), True)

    def test_a_lone_head_on_staff_and_ledger_lines_has_no_stem(self) -> None:
        page = _page()
        lines = draw_hand_staff(
            page, 160, 20, 580, UNIT, wobble=0, slope=0, rng=np.random.default_rng(1)
        )
        below = int(lines(300)[4]) + UNIT  # the first ledger line below the staff
        cv2.line(page, (300 - UNIT, below), (300 + UNIT, below), 0, 2)
        _head(page, 300, below)
        self.assertIs(has_stem(page, 300, float(below), UNIT), False)
        between = int((lines(450)[1] + lines(450)[2]) / 2)  # a head in a space touches two lines
        _head(page, 450, between)
        self.assertIs(has_stem(page, 450, float(between), UNIT), False)

    def test_a_straight_down_stem_is_found_and_a_far_barline_is_not_a_stem(self) -> None:
        page = _page()
        _head(page, 200, 200)
        cv2.line(page, (200 - UNIT // 2, 200), (200 - UNIT // 2, 200 + 3 * UNIT), 0, 3)
        self.assertIs(has_stem(page, 200, 200, UNIT), True)
        _head(page, 400, 200)
        barline = 400 + int(2.5 * UNIT)
        cv2.line(page, (barline, 200 - 2 * UNIT), (barline, 200 + 2 * UNIT), 0, 3)
        self.assertIs(has_stem(page, 400, 200, UNIT), False)

    def test_hollow_whole_note_is_not_a_slip(self) -> None:
        page = _page()
        _head(page, 200, 200, filled=False)
        self.assertFalse(head_filled(page, 200, 200, UNIT))
        self.assertFalse(is_slip(False, False, "whole"))

    def test_filled_stemless_head_is_a_slip(self) -> None:
        self.assertTrue(is_slip(False, True, "whole"))
        self.assertTrue(is_slip(False, True, "half"))

    def test_outside_the_picture_is_unknown(self) -> None:
        self.assertIsNone(has_stem(_page(), -50, 200, UNIT))
        self.assertFalse(is_slip(None, True, "quarter"))


if __name__ == "__main__":
    unittest.main()


class TestStemComment(unittest.TestCase):
    def test_the_comment_is_written_only_with_confidence(self) -> None:
        from homr.music_xml import model as m  # noqa: PLC0415
        from homr.music_xml.writer import write_part  # noqa: PLC0415

        note = m.Note(staff=1, voice=1, stem_missing=True, pitch=m.Pitch("C", "4"))
        part = m.Part(id="P1", has_two_staves=False, measures=[m.Measure(number=1, items=[note])])
        self.assertIn("stem: none", ET.tostring(write_part(part, True), encoding="unicode"))
        self.assertNotIn("stem: none", ET.tostring(write_part(part), encoding="unicode"))


class TestMarkStems(unittest.TestCase):
    def test_the_unit_is_scaled_to_the_input_picture(self) -> None:
        from types import SimpleNamespace  # noqa: PLC0415

        from homr.handwritten.read import mark_stems  # noqa: PLC0415
        from homr.handwritten.staves import _ink  # noqa: PLC0415
        from homr.staff_parsing import SystemReading  # noqa: PLC0415
        from homr.transformer.vocabulary import EncodedSymbol  # noqa: PLC0415

        big = 2 * UNIT  # the input picture is twice the size the staves were found on
        page = np.full((800, 1200), 255, np.uint8)
        for x, stemmed in ((200, True), (500, False), (800, True)):
            cv2.ellipse(page, (x, 400), (big * 6 // 10, big // 2), -20, 0, 360, 0, -1)
            if stemmed:
                cv2.line(page, (x + big // 2, 400), (x + big // 2, 400 - 3 * big), 0, 6)
        symbols = []
        for x in (200, 500, 800):
            symbol = EncodedSymbol("note_4")
            symbol.image_coordinates = (x, 400)
            symbols.append(symbol)
        rest = EncodedSymbol("rest_4")
        rest.image_coordinates = (500, 400)
        staff = SimpleNamespace(average_unit_size=UNIT)
        mark_stems(
            [SystemReading((False,), [[*symbols, rest]])],
            [SimpleNamespace(staffs=[staff])],  # type: ignore[list-item]
            _ink(page),
            2.0,
        )
        self.assertEqual([s.stem for s in symbols], [True, False, True])
        self.assertEqual([s.filled for s in symbols], [True, True, True])
        self.assertIsNone(rest.stem)
