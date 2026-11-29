import unittest

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from training.transformer.training_vocabulary import read_token_lines


class TestTiesAcrossVoices(unittest.TestCase):

    def test_tie_into_another_voice_of_the_staff(self) -> None:
        """The second note of a tie can be in the other voice, where the chord splits."""
        split = """clef_G2 . . . . upper
timeSignature4/4 . . . . .
note_1 C4 _ _ slurStart upper&note_1 E4 _ _ _ upper
barline . . . . .
note_2 E4 _ _ _ upper&note_2 C4 _ _ slurStop upper2
note_2 F4 _ _ _ upper&note_2 D4 _ _ _ upper2
barline . . . . ."""
        tokens = read_token_lines(split.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        self.assertEqual(len(list(xml.iter("slur"))), 0)
        self.assertEqual([t.get("type") for t in xml.iter("tied")], ["start", "stop"])

    def test_slur_between_the_same_pitch_with_notes_between_is_no_tie(self) -> None:
        apart = """clef_G2 . . . . upper
timeSignature4/4 . . . . .
note_4 C4 _ _ slurStart upper
note_4 D4 _ _ _ upper
note_2 C4 _ _ slurStop upper
barline . . . . ."""
        tokens = read_token_lines(apart.splitlines())
        xml = generate_xml(XmlGeneratorArguments(), [tokens], "")
        self.assertEqual(len(list(xml.iter("slur"))), 2)
        self.assertEqual(len(list(xml.iter("tied"))), 0)


if __name__ == "__main__":
    unittest.main()
