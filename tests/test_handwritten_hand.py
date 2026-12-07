import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from homr.handwritten.staves import find_staves
from training.handwritten.hand import (
    HandStyle,
    NotFiveLines,
    draw_by_hand,
    draw_hand_staff,
    handwrite,
    measure_style,
    vary,
)
from training.omr_datasets.convert_lieder import get_svg_voice_count
from training.omr_datasets.music_xml_parser import music_xml_file_to_tokens
from training.omr_datasets.verovio_staffs import split_into_staffs
from training.transformer.image_utils import crop_info_path

# Notes on distinct steps (counted in half-spaces from the bottom line E4 = 0):
# C4 (-2), E4 (0), F4 (1), B4 (4), D5 (6), F5 (8), A5 (10)
SCALE_XML = """<score-partwise version="4.0"><part-list>
  <score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
  <measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key>
    <time><beats>4</beats><beat-type>4</beat-type></time>
    <clef><sign>G</sign><line>2</line></clef></attributes>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration>
      <voice>1</voice><type>quarter</type></note>
    <note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration>
      <voice>1</voice><type>quarter</type></note>
    <note><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration>
      <voice>1</voice><type>quarter</type></note>
    <note><pitch><step>B</step><octave>4</octave></pitch><duration>1</duration>
      <voice>1</voice><type>quarter</type></note>
  </measure>
  <measure number="2">
    <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration>
      <voice>1</voice><type>half</type></note>
    <note><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration>
      <voice>1</voice><type>quarter</type></note>
    <note><pitch><step>A</step><octave>5</octave></pitch><duration>1</duration>
      <voice>1</voice><type>quarter</type></note>
  </measure>
  </part></score-partwise>"""


# A piano part: a grand staff, two staves in one part
PIANO_XML = """<score-partwise version="4.0"><part-list>
  <score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
  <measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key>
    <time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>
    <clef number="1"><sign>G</sign><line>2</line></clef>
    <clef number="2"><sign>F</sign><line>4</line></clef></attributes>
    <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration>
      <voice>1</voice><type>whole</type><staff>1</staff></note>
    <backup><duration>4</duration></backup>
    <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration>
      <voice>5</voice><type>whole</type><staff>2</staff></note>
  </measure>
  <measure number="2">
    <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration>
      <voice>1</voice><type>whole</type><staff>1</staff></note>
    <backup><duration>4</duration></backup>
    <note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration>
      <voice>5</voice><type>whole</type><staff>2</staff></note>
  </measure>
  </part></score-partwise>"""

# The style measured from Bajun's drawings: a thin pen against a wide staff space
BAJUN = HandStyle(
    unit=102.1875,
    pen=5.0,
    wobble=3.0334,
    spacing_jitter=0.2214,
    slope=1.0487,
    top_drift=1.6237,
    notehead_scale=1.3,
)


def _render_crop(folder: str, xml: str = SCALE_XML) -> tuple[np.ndarray, dict]:
    xml_path = Path(folder) / "scale.musicxml"
    xml_path.write_text(xml, encoding="utf-8")
    voices = music_xml_file_to_tokens(str(xml_path))
    staves_per_part = [get_svg_voice_count(v) for v in voices]
    staffs = split_into_staffs(
        str(xml_path), voices, staves_per_part, {0}, False, folder, font="Petaluma"
    )
    _, image_file, _, _ = staffs[0]
    crop = cv2.imread(image_file, cv2.IMREAD_GRAYSCALE)
    assert crop is not None  # noqa: S101
    info = json.loads(Path(crop_info_path(image_file)).read_text(encoding="utf-8"))
    return crop, info


def _printed_step(box: list[float], info: dict) -> int:
    cy = (box[1] + box[3]) / 2.0
    bottom = float(info["lines"][1])
    half_space = float(info["staff_space"]) / 2.0
    return round((bottom - cy) / half_space)


def _handwritten_step(box: tuple[float, float, float, float], grid: list) -> int:
    xm = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    xs = np.array([p.x for p in grid], dtype=float)
    ys = np.array([np.interp(xm, xs, [p.y[k] for p in grid]) for k in range(5)], dtype=float)
    # Piecewise step coordinates: line k (0=top..4=bottom) is step 2 * (4 - k).
    line_steps = np.array([8.0, 6.0, 4.0, 2.0, 0.0])
    if ys[0] <= cy <= ys[4]:
        # ys is increasing from top (step 8) to bottom (step 0)
        return round(float(np.interp(cy, ys, line_steps)))
    unit = float(np.median(np.diff(ys)))
    if cy < ys[0]:
        return round(8.0 + (ys[0] - cy) / (unit / 2.0))
    return round((ys[4] - cy) / (unit / 2.0))


class TestHandwrittenHand(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_measure_style_reads_a_drawn_staff(self) -> None:
        page = np.full((700, 1800), 255, np.uint8)
        draw_hand_staff(
            page,
            top=220,
            left=80,
            right=1720,
            unit=70,
            wobble=3,
            slope=1.5,
            rng=np.random.default_rng(11),
            pen=5,
        )
        style = measure_style(page)
        self.assertLess(abs(style.unit - 70.0), 7.0)
        self.assertLessEqual(abs(style.pen - 5.0), 1.0)
        self.assertLessEqual(abs(style.wobble - 3.0), 1.5)

        style_file = Path(self.tmp.name) / "style.json"
        style.save(style_file)
        loaded = HandStyle.load(style_file)
        self.assertEqual(loaded, style)

        varied = vary(style, np.random.default_rng(12))
        self.assertTrue(0.75 * style.unit <= varied.unit <= 1.25 * style.unit)
        self.assertTrue(abs(varied.slope - style.slope) <= 3.0)

    def test_handwritten_staff_is_found_and_follows_the_wobble(self) -> None:
        crop, info = _render_crop(self.tmp.name)
        style = HandStyle(
            unit=32.0,
            pen=3.0,
            wobble=2.5,
            spacing_jitter=0.12,
            slope=1.8,
            top_drift=1.1,
            notehead_scale=1.25,
        )
        drawn, _ = handwrite(crop, info, style, np.random.default_rng(2))
        staves = find_staves(drawn)
        self.assertEqual(len(staves), 1)
        gaps = [d for p in staves[0].grid for d in np.diff(p.y)]
        measured_unit = float(np.median(gaps))
        self.assertLess(abs(measured_unit - style.unit), 0.25 * style.unit)

    def test_noteheads_stay_on_their_line(self) -> None:
        crop, info = _render_crop(self.tmp.name)
        before_steps = [
            _printed_step(box, info)
            for kind, box in info["symbols"]
            if kind.startswith("notehead-")
        ]
        self.assertEqual(before_steps, [-2, 0, 1, 4, 6, 8, 10])

        style = HandStyle(
            unit=36.0,
            pen=3.0,
            wobble=3.0,
            spacing_jitter=0.15,
            slope=-2.0,
            top_drift=1.2,
            notehead_scale=1.3,
        )
        drawn, moved = handwrite(crop, info, style, np.random.default_rng(5))
        staves = find_staves(drawn)
        self.assertEqual(len(staves), 1)
        after_steps = [
            _handwritten_step(box, staves[0].grid)
            for kind, box in moved
            if kind.startswith("notehead-")
        ]
        self.assertEqual(after_steps, before_steps)

    def test_same_seed_same_picture(self) -> None:
        crop, info = _render_crop(self.tmp.name)
        style = HandStyle(
            unit=30.0,
            pen=3.0,
            wobble=2.0,
            spacing_jitter=0.1,
            slope=1.0,
            top_drift=1.05,
            notehead_scale=1.2,
        )
        pic_a, boxes_a = handwrite(crop, info, style, np.random.default_rng(3))
        pic_b, boxes_b = handwrite(crop, info, style, np.random.default_rng(3))
        self.assertTrue(np.array_equal(pic_a, pic_b))
        self.assertEqual(boxes_a, boxes_b)

    def test_a_grand_staff_crop_is_refused(self) -> None:
        # Both staves of a grand staff come in one crop; drawing them as one hand staff would
        # squeeze ten lines' symbols onto five
        crop, info = _render_crop(self.tmp.name, PIANO_XML)
        with self.assertRaises(NotFiveLines):
            handwrite(crop, info, BAJUN, np.random.default_rng(0))

    def test_faint_printed_lines_still_count_as_five(self) -> None:
        # A line rasterised across two pixel rows is two rows of light grey (144), none dark
        crop, info = _render_crop(self.tmp.name)
        for k in range(5):
            y = int(round(float(info["lines"][0]) + k * float(info["staff_space"])))
            row = crop[y - 2 : y + 3]
            row[row < 255] = 255  # noqa: PLR2004
            crop[y : y + 2, 40:-10] = 144
        handwrite(crop, info, BAJUN, np.random.default_rng(0))  # doesn't raise NotFiveLines

    def test_stems_and_ledger_lines_survive_a_thin_pen(self) -> None:
        crop, info = _render_crop(self.tmp.name)
        drawn, moved = handwrite(crop, info, BAJUN, np.random.default_rng(0))
        ink = drawn < 128  # noqa: PLR2004 - half ink
        dark = drawn < 64  # noqa: PLR2004 - as a pen draws it, not a grey blur
        unit = BAJUN.unit
        heads = [box for kind, box in moved if kind.startswith("notehead-")]
        for x0, y0, x1, y1 in heads:
            # The stem: a vertical stroke at least two spaces long beside the head, as wide as
            # the pen less a pixel at half ink and with a dark core (the pen is 5 px against
            # 1.5 px printed and scaled up eight and a half times)
            left, right = int(x0 - 0.3 * unit), int(x1 + 0.3 * unit)
            top, bottom = max(0, int(y0 - 3.5 * unit)), int(y1 + 3.5 * unit)
            stem_length = int(2 * unit)
            width = max(1, int(BAJUN.pen) - 1)
            wide = cv2.erode(
                ink[top:bottom, left:right].astype(np.uint8), np.ones((stem_length, width))
            )
            solid = cv2.erode(
                dark[top:bottom, left:right].astype(np.uint8), np.ones((stem_length, 2))
            )
            self.assertTrue(wide.any(), f"no stem at {x0:.0f}")
            self.assertTrue(solid.any(), f"grey stem at {x0:.0f}")
        # C4 hangs on a ledger line below the staff and A5 on one above it: the ledger is dark
        # along a space and a half (it is printed nearly two spaces long) around the head
        for x0, y0, x1, y1 in (heads[0], heads[-1]):
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            band = dark[int(cy - 0.35 * unit) : int(cy + 0.35 * unit) + 1]
            columns = band[:, int(cx - 0.75 * unit) : int(cx + 0.75 * unit)].any(axis=0)
            self.assertGreater(columns.mean(), 0.95, f"ledger at {cx:.0f} broken")

    def test_layers_make_the_picture(self) -> None:
        crop, info = _render_crop(self.tmp.name)
        style = HandStyle(30.0, 3.0, 2.0, 0.1, 1.0, 1.05, 1.2)
        drawing = draw_by_hand(crop, info, style, np.random.default_rng(3))
        picture, boxes = handwrite(crop, info, style, np.random.default_rng(3))
        self.assertTrue(np.array_equal(drawing.picture(), picture))
        self.assertEqual(drawing.boxes, boxes)
        self.assertTrue(np.array_equal(picture, np.minimum(drawing.lines, drawing.symbols)))
        # The ledger lines are drawn with the staff, not with the symbols: C4's ledger runs
        # through its head on the line layer
        x0, y0, x1, y1 = boxes[1][1]  # C4, after the clef
        cy = int((y0 + y1) / 2)
        band = drawing.lines[cy - 4 : cy + 5, int(x0) : int(x1)] < 128  # noqa: PLR2004
        self.assertGreater(band.any(axis=0).mean(), 0.95)


if __name__ == "__main__":
    unittest.main()
