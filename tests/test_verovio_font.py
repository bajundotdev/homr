# ruff: noqa: S101
import shutil
from pathlib import Path
from unittest import mock

import cv2

from training.omr_datasets.verovio_staffs import (
    RASTER_WIDTH,
    _rasterize,
    render,
    symbol_kinds_of_mei,
)

# Treble clef; C4 half, D4 quarter, quarter rest | E4 whole
MUSICXML = """<score-partwise version="4.0"><part-list>
  <score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
  <measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key>
    <time><beats>4</beats><beat-type>4</beat-type></time>
    <clef><sign>G</sign><line>2</line></clef></attributes>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration>
      <voice>1</voice><type>half</type></note>
    <note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration>
      <voice>1</voice><type>quarter</type></note>
    <note><rest/><duration>1</duration><voice>1</voice><type>quarter</type></note>
  </measure>
  <measure number="2">
    <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration>
      <voice>1</voice><type>whole</type></note>
  </measure>
  </part></score-partwise>"""


def _score_file(tmp_path: Path) -> str:
    file = tmp_path / "piece.musicxml"
    file.write_text(MUSICXML)
    return str(file)


def test_font_is_used(tmp_path: Path) -> None:
    file = _score_file(tmp_path)
    petaluma = render(file, "piece", font="Petaluma")
    leipzig = render(file, "piece", font="Leipzig")
    assert petaluma.pages[0] != leipzig.pages[0]


def test_staff_symbols_have_classes_and_boxes(tmp_path: Path) -> None:
    score = render(_score_file(tmp_path), "piece", font="Leipzig")
    assert len(score.systems) == 1
    staffs = score.systems[0].staffs
    assert len(staffs) == 1
    staff = staffs[0]
    assert sorted(c for c, _ in staff.symbols) == sorted(
        ["notehead-half", "notehead-full", "rest-4", "notehead-whole", "clef-G"]
    )
    for _, (x0, y0, x1, y1) in staff.symbols:
        assert x1 > x0
        assert y1 > y0
        assert staff.left <= x0
        assert x1 <= staff.right


def test_rasterize_without_rsvg_uses_cairo(tmp_path: Path) -> None:
    svg = render(_score_file(tmp_path), "piece", font="Leipzig").pages[0]
    png = tmp_path / "page.png"
    with mock.patch.object(shutil, "which", return_value=None):
        _rasterize(svg, str(png))
    image = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    assert image is not None
    assert image.shape[1] == RASTER_WIDTH
    assert image.min() < 128  # noqa: PLR2004 - something is drawn
    assert image[0, 0] == 255  # noqa: PLR2004 - white background


def test_symbol_kinds_skip_breve_and_keep_quarter() -> None:
    mei = (
        '<mei xmlns="http://www.music-encoding.org/ns/mei" '
        'xmlns:xml="http://www.w3.org/XML/1998/namespace">'
        '<layer><note xml:id="breve1" dur="breve" pname="c" oct="4"/>'
        '<note xml:id="quarter1" dur="4" pname="d" oct="4"/></layer></mei>'
    )
    kinds = symbol_kinds_of_mei(mei)
    assert "breve1" not in kinds
    assert kinds["quarter1"] == "notehead-full"
