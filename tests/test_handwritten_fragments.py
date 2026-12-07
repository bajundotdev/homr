import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from tests.test_handwritten_hand import SCALE_XML
from training.handwritten.fragments import cut_fragment, plan_fragments
from training.omr_datasets.music_xml_parser import music_xml_file_to_tokens
from training.omr_datasets.verovio_staffs import split_into_staffs
from training.transformer.image_utils import read_crop_info

# Two parts. The first: two sharps, 3/4 and a bass clef in bar 1, a treble clef from bar 2 on,
# no sharps from bar 3 on, and in bar 3 a lyric, words, a chord symbol and a dynamic
DUO_XML = """<score-partwise version="4.0">
  <work><work-title>Duo</work-title></work>
  <part-list>
  <score-part id="P1"><part-name>Cello</part-name></score-part>
  <score-part id="P2"><part-name>Flute</part-name></score-part></part-list>
  <part id="P1">
  <measure number="1"><attributes><divisions>1</divisions><key><fifths>2</fifths></key>
    <time><beats>3</beats><beat-type>4</beat-type></time>
    <clef><sign>F</sign><line>4</line></clef></attributes>
    <note><pitch><step>D</step><octave>3</octave></pitch><duration>3</duration>
      <voice>1</voice><type>half</type><dot/></note>
  </measure>
  <measure number="2"><attributes><clef><sign>G</sign><line>2</line></clef></attributes>
    <note><pitch><step>A</step><octave>4</octave></pitch><duration>3</duration>
      <voice>1</voice><type>half</type><dot/></note>
  </measure>
  <measure number="3"><attributes><key><fifths>0</fifths></key></attributes>
    <print new-system="yes"/>
    <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
    <direction placement="above"><direction-type><words>dolce</words></direction-type></direction>
    <direction placement="below"><direction-type><dynamics><p/></dynamics></direction-type>
      </direction>
    <note><pitch><step>C</step><octave>5</octave></pitch><duration>3</duration>
      <voice>1</voice><type>half</type><dot/>
      <lyric number="1"><syllabic>single</syllabic><text>Ah</text></lyric></note>
  </measure>
  <measure number="4">
    <note><pitch><step>B</step><octave>4</octave></pitch><duration>3</duration>
      <voice>1</voice><type>half</type><dot/></note>
  </measure>
  </part>
  <part id="P2">
  <measure number="1"><attributes><divisions>1</divisions>
    <time><beats>3</beats><beat-type>4</beat-type></time>
    <clef><sign>G</sign><line>2</line></clef></attributes>
    <note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note></measure>
  <measure number="2">
    <note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note></measure>
  <measure number="3">
    <note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note></measure>
  <measure number="4">
    <note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note></measure>
  </part></score-partwise>"""


def _duo() -> ET.Element:
    return ET.fromstring(DUO_XML)  # noqa: S314 - the test's own score


def _cut(start: int, count: int, part: int = 0) -> ET.Element:
    return ET.fromstring(cut_fragment(_duo(), part, start, count))  # noqa: S314


def _tokens(xml: str) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fragment.musicxml"
        path.write_text(xml, encoding="utf-8")
        voices = music_xml_file_to_tokens(str(path))
    return [symbol.rhythm for measure in voices[0] for symbol in measure]


class TestCutFragment(unittest.TestCase):
    def test_a_fragment_is_one_part_of_the_bars_asked_for(self) -> None:
        root = _cut(1, 2)
        self.assertEqual(len(root.findall("part")), 1)
        self.assertEqual(len(root.findall("part-list/score-part")), 1)
        measures = root.findall("part/measure")
        self.assertEqual(len(measures), 2)
        self.assertEqual([m.get("number") for m in measures], ["1", "2"])
        steps = [n.findtext("pitch/step") for n in root.iter("note")]
        self.assertEqual(steps, ["A", "C"])
        # The other part's fragment holds only its own rests
        other = _cut(1, 2, part=1)
        self.assertEqual(len(other.findall("part/measure/note/rest")), 2)

    def test_it_begins_with_the_clef_and_key_in_force_but_no_time_mid_piece(self) -> None:
        attributes = _cut(1, 1).findall("part/measure/attributes")
        self.assertEqual(len(attributes), 1)
        self.assertEqual(attributes[0].findtext("divisions"), "1")
        self.assertEqual(attributes[0].findtext("key/fifths"), "2")
        self.assertEqual(attributes[0].findtext("clef/sign"), "G")
        self.assertIsNone(attributes[0].find("time"))

    def test_attributes_at_the_start_of_its_first_bar_win(self) -> None:
        attributes = _cut(2, 1).findall("part/measure/attributes")
        self.assertEqual(len(attributes), 1)
        self.assertEqual([k.findtext("fifths") for k in attributes[0].findall("key")], ["0"])
        self.assertEqual(attributes[0].findtext("clef/sign"), "G")

    def test_the_first_fragment_keeps_the_time_signature(self) -> None:
        attributes = _cut(0, 2).findall("part/measure/attributes")
        self.assertEqual(attributes[0].findtext("time/beats"), "3")
        self.assertEqual(attributes[0].findtext("clef/sign"), "F")
        tokens = _tokens(cut_fragment(_duo(), 0, 0, 2))
        self.assertIn("timeSignature/4", tokens)
        self.assertNotIn("timeSignature/4", _tokens(cut_fragment(_duo(), 0, 2, 2)))

    def test_text_is_left_out_and_dynamics_kept(self) -> None:
        root = _cut(2, 2)
        for tag in ("lyric", "harmony", "words", "print", "work", "part-name"):
            found = [e for e in root.iter(tag) if (e.text or "").strip() or len(e)]
            self.assertEqual(found, [], tag)
        self.assertIsNotNone(root.find("part/measure/direction/direction-type/dynamics"))
        self.assertIn("dynamic_p", _tokens(cut_fragment(_duo(), 0, 2, 2)))


class TestPlanFragments(unittest.TestCase):
    def test_fragments_of_one_or_two_bars_run_on_through_the_part(self) -> None:
        plan = plan_fragments(200, np.random.default_rng(3))
        position = 0
        for start, count in plan:
            self.assertEqual(start, position)
            self.assertIn(count, (1, 2))
            position += count
        self.assertGreaterEqual(position, 199)
        self.assertLessEqual(position, 200)
        two = sum(count == 2 for _start, count in plan) / len(plan)  # noqa: PLR2004
        self.assertGreater(two, 0.35)
        self.assertLess(two, 0.65)

    def test_the_plan_is_fixed_by_the_rng(self) -> None:
        self.assertEqual(
            plan_fragments(30, np.random.default_rng(1)),
            plan_fragments(30, np.random.default_rng(1)),
        )
        self.assertEqual(plan_fragments(1, np.random.default_rng(1)), [(0, 1)])
        self.assertEqual(plan_fragments(0, np.random.default_rng(1)), [])


class TestVerovioOptions(unittest.TestCase):
    def test_options_reach_verovio(self) -> None:
        # Tighter note spacing, as a sketch has, draws the same bars shorter
        widths = []
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scale.musicxml"
            path.write_text(SCALE_XML, encoding="utf-8")
            voices = music_xml_file_to_tokens(str(path))
            for name, options in (("wide", None), ("tight", {"spacingLinear": 0.1})):
                folder = Path(tmp) / name
                folder.mkdir()
                staffs = split_into_staffs(
                    str(path), voices, [1], {0}, False, str(folder), "Petaluma", options
                )
                self.assertEqual(len(staffs), 1)
                info = read_crop_info(staffs[0][1])
                assert info is not None  # noqa: S101
                lefts = [box[0] for _kind, box in info["symbols"]]
                widths.append((max(lefts) - min(lefts)) / info["staff_space"])
        self.assertLess(widths[1], 0.8 * widths[0])


if __name__ == "__main__":
    unittest.main()
