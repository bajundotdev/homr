import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace
from typing import Any

import numpy as np

from homr.music_xml import model as m
from homr.music_xml.writer import write_part
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.decoder_inference import ScoreDecoder, pick
from homr.transformer.vocabulary import EncodedSymbol


class _Output:
    def __init__(self, array: Any) -> None:
        self.array = array

    def numpy(self) -> Any:
        return self.array


class _Binding:
    def __init__(self, session: "_Session") -> None:
        self.session = session

    def bind_cpu_input(self, *_: Any) -> None:
        pass

    def bind_ortvalue_input(self, *_: Any) -> None:
        pass

    def bind_output(self, *_: Any) -> None:
        pass

    def get_outputs(self) -> list[_Output]:
        step = self.session.step
        self.session.step += 1
        return self.session.steps[step]


class _Session:
    """Stands in for the ONNX session and returns fixed scores per step."""

    def __init__(self, steps: list[list[_Output]]) -> None:
        self.steps = steps
        self.step = 0

    def io_binding(self) -> _Binding:
        return _Binding(self)

    def run_with_iobinding(self, iobinding: Any) -> None:
        pass


def _scores(*values: float) -> _Output:
    return _Output(np.array([[list(values)]], dtype=np.float32))


def _step(rhythm: _Output, pitch: _Output) -> list[_Output]:
    # rhythms, pitchs, lifts, positions, articulations, slurs, attention, then the cache
    return [
        rhythm,
        pitch,
        _scores(0.0, 3.0),
        _scores(0.0, 3.0),
        _scores(0.0, 3.0),
        _scores(0.0, 3.0),
        _Output(np.zeros((2,))),
        *[_Output(np.zeros((1,)))] * 4,  # the cache, decoder_depth * 4
    ]


def _softmax_max(*values: float) -> float:
    exp = np.exp(np.array(values) - max(values))
    return float(exp.max() / exp.sum())


class ConfidenceTest(unittest.TestCase):
    def test_pick_returns_the_best_class_and_its_probability(self) -> None:
        index, probability = pick(np.array([[[0.0, 2.0, 0.0]]]))
        self.assertEqual(index, 1)
        self.assertAlmostEqual(probability, 0.787, places=3)

    def test_symbols_carry_confidence(self) -> None:
        config = SimpleNamespace(
            max_seq_len=4,
            eos_token=2,
            rhythm_vocab={"[PAD]": 0, "note_4": 1, "[EOS]": 2},
            pitch_vocab={"[PAD]": 0, ".": 1, "C4": 2},
            lift_vocab={"[PAD]": 0, "_": 1},
            articulation_vocab={"[PAD]": 0, "_": 1},
            slur_vocab={"[PAD]": 0, "_": 1},
            position_vocab={"[PAD]": 0, "upper": 1},
            decoder_heads=2,
            decoder_dim=4,
            decoder_depth=1,
        )
        rhythm = _scores(0.0, 1.5, 0.0)
        pitch = _scores(0.0, 0.0, 0.5)
        session = _Session(
            [_step(rhythm, pitch), _step(_scores(0.0, 0.0, 4.0), _scores(0.0, 0.0, 0.5))]
        )
        decoder = ScoreDecoder(session, False, False, config)  # type: ignore[arg-type]
        symbols = decoder.generate(
            np.array([[0]]), np.array([[0]]), context=np.zeros((1, 1, 4), dtype=np.float32)
        )
        self.assertEqual(len(symbols), 1)
        self.assertEqual((symbols[0].rhythm, symbols[0].pitch), ("note_4", "C4"))
        expected = min(_softmax_max(0.0, 1.5, 0.0), _softmax_max(0.0, 0.0, 0.5))
        self.assertAlmostEqual(symbols[0].confidence or 0.0, expected, places=5)
        self.assertLess(expected, _softmax_max(0.0, 1.5, 0.0))

    def test_writer_adds_confidence_only_when_asked(self) -> None:
        self.assertFalse(XmlGeneratorArguments().confidence)
        part = _part_with(
            m.Note(
                staff=1,
                voice=1,
                pitch=m.Pitch("C", "4"),
                duration=4,
                type="quarter",
                image_position=(10, 20),
                confidence=0.41,
            )
        )
        default = ET.tostring(write_part(part), encoding="unicode")
        asked = ET.tostring(write_part(part, confidence=True), encoding="unicode")
        self.assertNotIn("confidence", default)
        self.assertIn("<!-- imgpos: 10, 20 --><!-- confidence: 0.41 --></note>", asked)
        self.assertEqual(asked.replace("<!-- confidence: 0.41 -->", ""), default)

    def test_time_signature_confidence_is_written(self) -> None:
        part = _part_with(m.Time("3", "4", 0, confidence=0.3))
        asked = ET.tostring(write_part(part, confidence=True), encoding="unicode")
        self.assertIn("<!-- confidence: 0.30 --></time>", asked)
        self.assertNotIn("confidence", ET.tostring(write_part(part), encoding="unicode"))

    def test_an_inferred_time_signature_is_a_guess(self) -> None:
        voice = [
            EncodedSymbol("clef_G2"),
            *[EncodedSymbol("note_4", "C4") for _ in range(3)],
            EncodedSymbol("barline"),
            *[EncodedSymbol("note_4", "D4") for _ in range(3)],
            EncodedSymbol("barline"),
        ]
        asked = ET.tostring(
            generate_xml(XmlGeneratorArguments(None, None, None, confidence=True), [voice], ""),
            encoding="unicode",
        )
        self.assertIn(
            "<beats>3</beats><beat-type>4</beat-type><!-- confidence: 0.00 --></time>", asked
        )
        printed = ET.tostring(
            generate_xml(XmlGeneratorArguments(None, None, None), [voice], ""), encoding="unicode"
        )
        self.assertIn("<beats>3</beats><beat-type>4</beat-type></time>", printed)
        self.assertNotIn("confidence", printed)

    def test_an_inherited_time_signature_is_not_a_guess(self) -> None:
        voice = [EncodedSymbol("clef_G2"), *[EncodedSymbol("note_4", "C4") for _ in range(3)]]
        asked = ET.tostring(
            generate_xml(
                XmlGeneratorArguments(None, None, None, confidence=True), [voice], "", [("3", "4")]
            ),
            encoding="unicode",
        )
        self.assertIn("<beats>3</beats><beat-type>4</beat-type></time>", asked)
        self.assertNotIn("confidence: 0.00", asked)


def _part_with(item: m.Item) -> m.Part:
    part = m.Part("P1", False)
    measure = m.Measure(1)
    measure.items.append(item)
    part.measures.append(measure)
    return part


if __name__ == "__main__":
    unittest.main()
