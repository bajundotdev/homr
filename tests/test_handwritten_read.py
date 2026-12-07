import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from homr.handwritten import read
from homr.handwritten.read import (
    READER_FILES,
    NoReaderFound,
    NoStaffFound,
    read_handwritten,
)
from homr.main import ProcessingConfig
from homr.transformer.configs import default_config
from training.handwritten.hand import draw_hand_staff

UNIT = 20
WEIGHTS = os.path.exists(default_config.filepaths.encoder_path) and os.path.exists(
    default_config.filepaths.decoder_path
)


def _config() -> ProcessingConfig:
    return ProcessingConfig(False, False, False, False, -1, False, False, False, False)


def _cli(*args: str) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "homr.handwritten", *args]
    return subprocess.run(command, check=False, capture_output=True, text=True)  # noqa: S603


class TestHandwrittenRead(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def _save(self, name: str, image: np.ndarray) -> str:
        path = os.path.join(self.folder.name, name)
        cv2.imwrite(path, image)
        return path

    def test_no_staff_is_a_clear_error(self) -> None:
        page = np.full((600, 1200), 255, np.uint8)
        for k, words in enumerate(("dear diary", "notes for tuesday", "buy milk")):
            cv2.putText(page, words, (60, 120 + 140 * k), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2, 0, 3)
        path = self._save("letter.png", page)
        with self.assertRaises(NoStaffFound) as raised:
            read_handwritten(path, _config())
        self.assertEqual(str(raised.exception), "No staff found on this picture.")
        result = _cli(path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("No staff found on this picture.", result.stderr)

    def test_staves_only_writes_the_count(self) -> None:
        page = np.full((700, 1200), 255, np.uint8)
        rng = np.random.default_rng(7)
        for top in (120, 120 + 9 * UNIT):  # 5 units apart: one block
            draw_hand_staff(page, top, 80, 1120, UNIT, wobble=2, slope=1, rng=rng)
        path = self._save("two.png", page)
        result = _cli(path, "--staves-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        found = json.loads(open(os.path.join(self.folder.name, "two.staves.json")).read())
        self.assertEqual(found["staves"], 2)
        self.assertEqual(found["blocks"], 1)
        self.assertEqual(found["systems"], [[1, 1]])
        self.assertFalse(os.path.exists(os.path.join(self.folder.name, "two.musicxml")))

    def test_missing_reader_is_a_clear_error(self) -> None:
        path = self._save("page.png", np.full((300, 600), 255, np.uint8))
        half = os.path.join(self.folder.name, "half")
        os.mkdir(half)
        open(os.path.join(half, "encoder.onnx"), "wb").close()
        for reader in ("/nonexistent", half):
            result = _cli(path, "--staves-only", "--reader", reader)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("No reader at " + reader, result.stderr)

    def _reader(self, name: str, leave_out: str | None = None) -> str:
        """A reader folder with the four ONNX files and reader.json, but for leave_out."""
        reader = os.path.join(self.folder.name, name)
        os.mkdir(reader)
        for file in (*READER_FILES, "reader.json"):
            if file == leave_out:
                continue
            with open(os.path.join(reader, file), "w", encoding="utf-8") as f:
                f.write(json.dumps({"name": "h-test"}) if file == "reader.json" else "")
        return reader

    def test_reader_name_is_reported(self) -> None:
        reader = self._reader("reader")
        self.assertEqual(self._staves_only("--reader", reader)["reader"], "h-test")

    def test_incomplete_reader_is_refused(self) -> None:
        # train.py writes reader.json last: a folder without it is a run that didn't finish
        for leave_out in ("reader.json", "encoder_fp16.onnx", "decoder_fp16.onnx"):
            reader = self._reader("no-" + leave_out, leave_out)
            with self.assertRaises(NoReaderFound) as raised:
                read.reader_name(reader)
            self.assertEqual(str(raised.exception), "No reader at " + reader)
            with self.assertRaises(NoReaderFound):
                read_handwritten("unused.png", _config(), reader)

    def test_malformed_reader_json_is_refused(self) -> None:
        reader = self._reader("broken", "reader.json")
        with open(os.path.join(reader, "reader.json"), "w", encoding="utf-8") as f:
            f.write("{not json")
        with self.assertRaises(NoReaderFound):
            read.reader_name(reader)

    def test_gpu_path_gets_the_fp16_pair(self) -> None:
        reader = self._reader("gpu")
        page = np.full((700, 1200), 255, np.uint8)
        draw_hand_staff(page, 120, 80, 1120, UNIT, wobble=2, slope=1, rng=np.random.default_rng(7))
        path = self._save("gpu.png", page)
        with mock.patch.object(read, "read_systems", return_value=[]) as read_systems:
            read_handwritten(path, _config(), reader)
        paths = read_systems.call_args.kwargs["config"].filepaths
        self.assertEqual(paths.encoder_path, os.path.join(reader, "encoder.onnx"))
        self.assertEqual(paths.decoder_path, os.path.join(reader, "decoder.onnx"))
        self.assertEqual(paths.encoder_path_fp16, os.path.join(reader, "encoder_fp16.onnx"))
        self.assertEqual(paths.decoder_path_fp16, os.path.join(reader, "decoder_fp16.onnx"))

    def test_stock_reader_is_reported(self) -> None:
        self.assertEqual(self._staves_only()["reader"], "stock-617")

    def _staves_only(self, *extra: str) -> dict:
        page = np.full((700, 1200), 255, np.uint8)
        rng = np.random.default_rng(7)
        draw_hand_staff(page, 120, 80, 1120, UNIT, wobble=2, slope=1, rng=rng)
        path = self._save("one.png", page)
        result = _cli(path, "--staves-only", *extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(os.path.join(self.folder.name, "one.staves.json"), encoding="utf-8") as f:
            return json.load(f)

    def _scale(self, name: str, stems: bool) -> str:
        page = np.full((500, 1400), 255, np.uint8)
        lines = draw_hand_staff(
            page, 180, 60, 1340, UNIT, wobble=1, slope=0, rng=np.random.default_rng(8)
        )
        for k in range(8):  # C4 (first ledger line below) up to C5, a step at a time
            x = 260 + 130 * k
            bottom = lines(x)[4]
            y = int(bottom + UNIT - k * UNIT / 2)
            cv2.ellipse(page, (x, y), (UNIT * 6 // 10, UNIT // 2), -20, 0, 360, 0, -1)
            if stems:
                cv2.line(page, (x + UNIT // 2, y), (x + UNIT // 2, y - 3 * UNIT), 0, 3)
            if k == 0:
                cv2.line(page, (x - UNIT, y), (x + UNIT, y), 0, 3)
        return self._save(name, page)

    @unittest.skipUnless(WEIGHTS, "the transformer weights are not downloaded")
    def test_stemless_scale_is_marked(self) -> None:
        path = self._scale("bare.png", stems=False)
        result = _cli(path)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(os.path.join(self.folder.name, "bare.musicxml"), encoding="utf-8") as f:
            xml = f.read()
        self.assertGreaterEqual(xml.count("<!-- stem: none -->"), 6)
        self.assertGreaterEqual(xml.count("<!-- confidence:"), 6)

    @unittest.skipUnless(WEIGHTS, "the transformer weights are not downloaded")
    def test_stemmed_scale_is_not_marked(self) -> None:
        path = self._scale("stemmed.png", stems=True)
        result = _cli(path)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(os.path.join(self.folder.name, "stemmed.musicxml"), encoding="utf-8") as f:
            xml = f.read()
        self.assertEqual(xml.count("<!-- stem: none -->"), 0)
        self.assertGreaterEqual(xml.count("<!-- confidence:"), 6)

    @unittest.skipUnless(WEIGHTS, "the transformer weights are not downloaded")
    def test_a_drawn_scale_becomes_musicxml(self) -> None:
        import music21  # noqa: PLC0415

        page = np.full((500, 1400), 255, np.uint8)
        lines = draw_hand_staff(
            page, 180, 60, 1340, UNIT, wobble=1, slope=0, rng=np.random.default_rng(8)
        )
        for k in range(8):  # C4 (first ledger line below) up to C5, a step at a time
            x = 260 + 130 * k
            bottom = lines(x)[4]
            y = int(bottom + UNIT - k * UNIT / 2)
            cv2.ellipse(page, (x, y), (UNIT * 6 // 10, UNIT // 2), -20, 0, 360, 0, -1)
            cv2.line(page, (x + UNIT // 2, y), (x + UNIT // 2, y - 3 * UNIT), 0, 3)
            if k == 0:
                cv2.line(page, (x - UNIT, y), (x + UNIT, y), 0, 3)
        path = self._save("scale.png", page)
        result = _cli(path)
        self.assertEqual(result.returncode, 0, result.stderr)
        score = music21.converter.parse(os.path.join(self.folder.name, "scale.musicxml"))
        assert isinstance(score, music21.stream.Score)  # noqa: S101
        self.assertEqual(len(score.parts), 1)
        self.assertGreaterEqual(len(score.flatten().notes), 6)
