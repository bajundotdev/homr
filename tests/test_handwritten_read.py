import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from homr.handwritten.read import NoStaffFound, read_handwritten
from homr.main import ProcessingConfig
from homr.transformer.configs import default_config
from tests.test_handwritten_staves import draw_hand_staff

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
        self.assertEqual(len(score.parts), 1)
        self.assertGreaterEqual(len(score.flatten().notes), 6)
