import unittest
from fractions import Fraction

from homr.music_xml.tokens import group_into_chords
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import EncodedSymbol
from training.transformer.training_vocabulary import read_token_lines

FIRST = "note_2. C5 _ _ _ upper\nnote_2. C5 _ _ _ upper\nbarline . . . . ."


def _tokens(time: str, *measures: str) -> list[EncodedSymbol]:
    """
    Measures such as "4. 8[ 8] 8[ 8- 8] r4.": note values, with [ - ] for the beams.
    """
    lines = ["clef_G2 _ _ _ _ upper", "keySignature_0 . . . . .", f"timeSignature{time} . . . . ."]
    beams = {"[": "beamStart", "-": "beamContinue", "]": "beamStop"}
    for measure in measures:
        ending = "barline"
        for word in measure.split():
            if word in ("||", "|."):
                ending = "doublebarline" if word == "||" else "bolddoublebarline"
                continue
            beam = beams.get(word[-1], "_")
            value = word.strip("[-]r")
            if word.startswith("r"):
                lines.append(f"rest_{value} _ _ _ _ upper")
            else:
                lines.append(f"note_{value} C5 _ _ {beam} upper")
        lines.append(f"{ending} . . . . .")
    return read_token_lines(lines)


def _durations(tokens: list[EncodedSymbol], number: int = -1) -> list[str]:
    """The notes of a measure in eighths, "D" for a duplet note."""
    xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
    divisions = int(xml.findtext(".//divisions", "0"))
    measure = xml.findall(".//measure")[number]
    result = []
    for note in measure.iter("note"):
        modification = note.find("time-modification")
        eighths = Fraction(int(note.findtext("duration", "0")) * 2, divisions)
        if modification is not None:
            assert modification.findtext("actual-notes") == "2"  # noqa: S101
            assert modification.findtext("normal-notes") == "3"  # noqa: S101
            assert eighths == Fraction(3, 2)  # noqa: S101
            result.append("D")
        else:
            result.append(str(eighths))
    return result


class TestDupletRestoration(unittest.TestCase):
    def test_a_pair_which_completes_the_measure(self) -> None:
        tokens = _tokens("12/8", "2. 2.", "4. 8[ 8] 4. r4.")
        self.assertEqual(_durations(tokens), ["3", "D", "D", "3", "3"])

    def test_several_pairs(self) -> None:
        tokens = _tokens("12/8", "2. 2.", "8[ 8] 8[ 8] 8[ 8] 8[ 8]")
        self.assertEqual(_durations(tokens), ["D"] * 8)

    def test_beams_tell_duplets_from_threes(self) -> None:
        tokens = _tokens("12/8", "2. 2.", "r4. 8[ 8- 8] 8[ 8] 8[ 8]")
        self.assertEqual(_durations(tokens), ["3", "1", "1", "1", "D", "D", "D", "D"])

    def test_duplets_sharing_a_beam(self) -> None:
        tokens = _tokens("12/8", "2. 2.", "8[ 8] 8[ 8] 8[ 8- 8- 8]")
        self.assertEqual(_durations(tokens), ["D"] * 8)

    def test_chords(self) -> None:
        tokens = _tokens("6/8", "2.", "4. 8[ 8]")
        chord = [t for t in tokens if t.rhythm == "note_8"]
        for note in chord:
            at = tokens.index(note)
            other = EncodedSymbol("note_8", "E5", "_", "_", "_", "upper")
            tokens[at:at] = [other, EncodedSymbol("chord")]
        self.assertEqual(_durations(tokens), ["3", "D", "D", "D", "D"])

    def test_what_is_no_duplet(self) -> None:
        for time, measure in [
            ("12/8", "4. 8[ 8- 8] 4. 8[ 8- 8]"),  # complete
            ("12/8", "4. 8[ 8] r8 4. r4."),  # complete, with a rest after the pair
            ("12/8", "4. 8 8 4. r4."),  # no beam: rather a note which was missed
            ("12/8", "8 8[ 8] 4. 4. 8"),  # not on a beat
            ("12/8", "4. 8[ 8] 4."),  # more is missing than the pair explains
            ("3/4", "4 8[ 8]"),  # not a compound meter
            ("4/4", "4 8[ 8] 4"),
        ]:
            with self.subTest(time=time, measure=measure):
                first = {"12/8": "2. 2.", "3/4": "2.", "4/4": "1"}[time]
                self.assertNotIn("D", _durations(_tokens(time, first, measure)))

    def test_either_of_two_pairs_could_be_the_duplet(self) -> None:
        # 11 eighths and two pairs which both start on a beat: it can't be told which
        tokens = _tokens("12/8", "2. 2.", "8[ 8] r8 8[ 8] r8 4. 8 8", "2. 2.")
        self.assertNotIn("D", _durations(tokens, 1))

    def test_a_pickup_and_the_end_which_makes_up_for_it(self) -> None:
        self.assertNotIn("D", _durations(_tokens("3/8", "8[ 8]", "4."), 0))
        self.assertNotIn("D", _durations(_tokens("6/8", "8", "2.", "4. 8[ 8] |."), 2))

    def test_a_duplet_before_a_double_barline(self) -> None:
        self.assertEqual(_durations(_tokens("6/8", "2.", "4. 8[ 8] ||", "2."), 1), ["3", "D", "D"])

    def test_several_duplets_at_the_end_of_a_section(self) -> None:
        self.assertEqual(_durations(_tokens("6/8", "2.", "8[ 8] 8[ 8] ||")), ["D"] * 4)

    def test_the_meter_of_the_previous_page(self) -> None:
        tokens = [t for t in _tokens("12/8", "4. 8[ 8] 4. r4.") if "timeSig" not in t.rhythm]
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "", [("12", "8")])
        self.assertEqual(len(xml.findall(".//time-modification")), 2)

    def test_each_pair_is_marked_as_one_tuplet(self) -> None:
        tokens = _tokens("6/8", "2.", "8[ 8] 8[ 8]")
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        marks = [t.get("type") for t in xml.iter("tuplet")]
        self.assertEqual(marks, ["start", "stop", "start", "stop"])
        types = {n.findtext("type") for n in xml.findall(".//measure")[-1].iter("note")}
        self.assertEqual(types, {"eighth"})

    def test_measures_are_as_long_as_their_meter(self) -> None:
        tokens = _tokens("12/8", "2. 2.", "8[ 8] 8[ 8] 4. 4.", "4. 8[ 8] 4 8 4 8")
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        divisions = int(xml.findtext(".//divisions", "0"))
        for measure in xml.findall(".//measure"):
            total = sum(int(n.findtext("duration", "0")) for n in measure.iter("note"))
            self.assertEqual(Fraction(total * 2, divisions), 12)

    def test_timing_of_the_other_hand(self) -> None:
        lines = [
            "clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower",
            "timeSignature6/8 . . . . .",
            "note_2. C5 _ _ _ upper&note_2. C3 _ _ _ lower",
            "barline . . . . .",
            "note_8 C5 _ _ beamStart upper&note_4. C3 _ _ _ lower",
            "note_8 D5 _ _ beamStop upper",
            "note_4. E5 _ _ _ upper&note_4. G3 _ _ _ lower",
            "barline . . . . .",
        ]
        tokens = read_token_lines(lines)
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        self.assertEqual(len(xml.findall(".//time-modification")), 2)
        starts = [g.start for g in group_into_chords(tokens) if g.is_notes()][1:]
        self.assertEqual(starts, [Fraction(0), Fraction(3, 16), Fraction(3, 8)])


if __name__ == "__main__":
    unittest.main()
