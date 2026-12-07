import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from mung.io import read_nodes_from_file

from tests.test_handwritten_hand import _render_crop
from training.handwritten import muscima
from training.handwritten.hand import HandStyle, draw_by_hand
from training.handwritten.muscima import (
    CLASS_MAP,
    SymbolBank,
    swap_drawing,
    swap_symbols,
)


class TestHandwrittenMuscima(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bank_dir = Path(self.tmp.name) / "bank"

    def _make_bank_with_distinct_widths(self) -> dict[str, int]:
        """Writes one solid black crop of height 20 and unique width per class."""
        widths: dict[str, int] = {}
        for idx, kind in enumerate(sorted(set(CLASS_MAP.values()))):
            folder = self.bank_dir / kind
            folder.mkdir(parents=True, exist_ok=True)
            w = 8 + 4 * idx  # 8, 12, 16, ..., 48 at height 20
            crop = np.zeros((20, w), dtype=np.uint8)
            cv2.imwrite(str(folder / f"w01-{idx}.png"), crop)
            widths[kind] = w
        return widths

    def test_swaps_keep_the_symbol_class(self) -> None:
        expected_widths = self._make_bank_with_distinct_widths()
        bank = SymbolBank.load(self.bank_dir)

        classes = sorted(expected_widths)
        page = np.full((160, 120 * len(classes) + 60), 255, dtype=np.uint8)
        symbols: list[tuple[str, tuple[float, float, float, float]]] = []
        for idx, kind in enumerate(classes):
            x0 = float(40 + 120 * idx)
            y0 = 60.0
            # Pre-fill printed box with grey 120; box height is 20 (scale = 1.0), and the box
            # is wide enough for the widest crop
            page[int(y0) : int(y0 + 20), int(x0) : int(x0 + 60)] = 120
            symbols.append((kind, (x0, y0, x0 + 60.0, y0 + 20.0)))

        out = swap_symbols(page, symbols, bank, np.random.default_rng(1), share=1.0)
        for idx, kind in enumerate(classes):
            cx = 40 + 120 * idx + 30
            region = out[50:90, cx - 35 : cx + 35]
            ys, xs = np.nonzero(region < 64)
            self.assertGreater(len(xs), 0, kind)
            pasted_w = int(xs.max() - xs.min() + 1)
            self.assertEqual(pasted_w, expected_widths[kind], kind)

    def test_unknown_classes_are_left_alone(self) -> None:
        self._make_bank_with_distinct_widths()
        bank = SymbolBank.load(self.bank_dir)

        page = np.full((120, 200), 255, dtype=np.uint8)
        rng = np.random.default_rng(9)
        pattern = rng.integers(0, 200, size=(30, 40), dtype=np.uint8)
        page[40:70, 60:100] = pattern
        before = page.copy()

        out = swap_symbols(
            page,
            [("dynamics", (60.0, 40.0, 100.0, 70.0))],
            bank,
            np.random.default_rng(2),
            share=1.0,
        )
        self.assertTrue(np.array_equal(out[40:70, 60:100], before[40:70, 60:100]))

    def test_crop_is_scaled_to_the_box(self) -> None:
        folder = self.bank_dir / "notehead-full"
        folder.mkdir(parents=True, exist_ok=True)
        # Drawn ellipse ink filling 24x30 crop
        crop = np.full((24, 30), 255, dtype=np.uint8)
        cv2.ellipse(crop, (15, 12), (14, 11), 0, 0, 360, 0, -1)
        cv2.imwrite(str(folder / "w01-0.png"), crop)
        bank = SymbolBank.load(self.bank_dir)

        page = np.full((200, 240), 255, dtype=np.uint8)
        box = (80.0, 50.0, 130.0, 90.0)  # box height = 40, centre = (105, 70)
        page[50:90, 80:130] = 0

        out = swap_symbols(
            page, [("notehead-full", box)], bank, np.random.default_rng(4), share=1.0
        )
        ys, xs = np.nonzero(out < 128)
        ink_h = float(ys.max() - ys.min() + 1)
        ink_cx = 0.5 * float(xs.min() + xs.max())
        ink_cy = 0.5 * float(ys.min() + ys.max())

        self.assertLessEqual(abs(ink_h - 40.0), 0.15 * 40.0)
        self.assertLessEqual(abs(ink_cx - 105.0), 2.0)
        self.assertLessEqual(abs(ink_cy - 70.0), 2.0)

    def test_a_crop_stays_inside_a_narrow_box(self) -> None:
        # Scaled to the box's height, a wide crop would paste over the box's neighbours
        folder = self.bank_dir / "notehead-full"
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "w01-0.png"), np.zeros((40, 40), dtype=np.uint8))
        bank = SymbolBank.load(self.bank_dir)
        page = np.full((140, 200), 255, dtype=np.uint8)
        box = (100.0, 50.0, 110.0, 90.0)
        out = swap_symbols(
            page, [("notehead-full", box)], bank, np.random.default_rng(4), share=1.0
        )
        ys, xs = np.nonzero(out < 128)
        self.assertGreater(len(xs), 0)
        self.assertGreaterEqual(int(xs.min()), 100)
        self.assertLessEqual(int(xs.max()), 109)
        self.assertGreaterEqual(int(ys.min()), 50)
        self.assertLessEqual(int(ys.max()), 89)

    def test_a_swap_keeps_the_staff_and_ledger_lines_running_through(self) -> None:
        # Hand-drawn lines run on through a symbol: a swap takes away the printed symbol's ink
        # only and the new symbol sits on the lines
        for kind in ("notehead-full", "notehead-half", "clef-G"):
            folder = self.bank_dir / kind
            folder.mkdir(parents=True, exist_ok=True)
            crop = np.full((30, 30), 255, dtype=np.uint8)
            cv2.line(crop, (0, 0), (29, 29), 0, 1)  # a thin stroke: most of the box stays blank
            cv2.imwrite(str(folder / "w01-0.png"), crop)
        bank = SymbolBank.load(self.bank_dir)
        crop, info = _render_crop(self.tmp.name)
        style = HandStyle(36.0, 3.0, 2.5, 0.12, 1.5, 1.1, 1.25)
        drawing = draw_by_hand(crop, info, style, np.random.default_rng(6))
        before = drawing.picture()
        out = swap_drawing(drawing, bank, np.random.default_rng(1), share=1.0)

        lines = drawing.lines < 128  # noqa: PLR2004
        inside = np.zeros(before.shape, dtype=bool)
        for kind, (x0, y0, x1, y1) in drawing.boxes:
            self.assertIn(kind, bank.crops)
            box = (slice(int(y0), int(np.ceil(y1))), slice(int(x0), int(np.ceil(x1))))
            inside[int(y0) - 1 : int(np.ceil(y1)) + 1, int(x0) - 1 : int(np.ceil(x1)) + 1] = True
            self.assertTrue(lines[box].any(), kind)  # a staff or ledger line crosses it
            self.assertTrue(np.all(out[box][lines[box]] < 128), kind)  # noqa: PLR2004
            # The printed symbol is gone: only the lines and the stroke are left in the box
            self.assertLess(np.count_nonzero(out[box] < 128), np.count_nonzero(before[box] < 128))
        # C4 and A5 hang on ledger lines, which are on the line layer
        for x0, y0, x1, y1 in (drawing.boxes[1][1], drawing.boxes[-1][1]):
            cy = int((y0 + y1) / 2)
            self.assertTrue(lines[cy - 3 : cy + 4, int(x0) : int(x1)].any(axis=0).all())
        self.assertTrue(np.array_equal(out[~inside], before[~inside]))

    def _write_document(self, annotations: Path, stem: str, nodes: str) -> None:
        annotations.mkdir(parents=True, exist_ok=True)
        xml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            f'<Nodes dataset="MUSCIMA-pp_2.0" document="{stem}">\n{nodes}\n</Nodes>'
        )
        (annotations / f"{stem}.xml").write_text(xml, encoding="utf-8")

    @staticmethod
    def _node(node_id: int, name: str, top: int, left: int, width: int, height: int) -> str:
        # Mask in mung's run-length form: the first 3 pixels are background, the rest ink
        ink = width * height - 3
        return (
            f"  <Node><Id>{node_id}</Id><ClassName>{name}</ClassName><Top>{top}</Top>"
            f"<Left>{left}</Left><Width>{width}</Width><Height>{height}</Height>"
            f"<Mask>0:3 1:{ink}</Mask></Node>"
        )

    def _page(self) -> np.ndarray:
        # CVC-MUSCIMA pages are binary with white ink (255) on black (0); one pixel inside
        # the note head's box stays background, so a crop cut from it is not a solid block.
        page = np.zeros((40, 60), dtype=np.uint8)
        page[10:14, 20:25] = 255
        return page

    def _build_real_release_layout(self, distortion: str = "ideal") -> Path:
        """MUSCIMA++ v2.0 annotations next to the CVC-MUSCIMA staff removal set as released."""
        root = Path(self.tmp.name) / "muscima"
        stem = f"CVC-MUSCIMA_W-03_N-01_D-{distortion}"
        nodes = "\n".join(
            [
                self._node(1, "noteheadHalf", 10, 20, 5, 4),
                self._node(2, "stem", 0, 24, 2, 12),
            ]
        )
        self._write_document(root / "v2.0" / "data" / "annotations", stem, nodes)
        image_dir = root / "CvcMuscima-Distortions" / distortion / "w-03" / "image"
        image_dir.mkdir(parents=True)
        cv2.imwrite(str(image_dir / "p001.png"), self._page())
        return root

    def _assert_crop_came_from_the_page(self, out_bank: Path) -> None:
        loaded = SymbolBank.load(out_bank)
        self.assertEqual(len(loaded.crops["notehead-half"]), 1)
        self.assertNotIn("stem", loaded.crops)
        crop = loaded.crops["notehead-half"][0]
        self.assertEqual(crop.shape, (4, 5))
        # the three leading pixels are outside the mask (paper), the masked ones are ink or grey
        self.assertTrue(np.any(crop == 0), "the crop is cut from the page, not a solid block")
        self.assertTrue(np.any(crop > 0), "the crop is cut from the page, not a solid block")

    def test_build_finds_the_cvc_muscima_image_of_each_document(self) -> None:
        muscima_dir = self._build_real_release_layout()
        out_bank = Path(self.tmp.name) / "built_bank"
        SymbolBank.build(muscima_dir, out_bank)
        self._assert_crop_came_from_the_page(out_bank)

    def test_build_keeps_hyphens_in_the_distortion_name(self) -> None:
        muscima_dir = self._build_real_release_layout("staffline-y-variation-v1")
        out_bank = Path(self.tmp.name) / "built_bank"
        SymbolBank.build(muscima_dir, out_bank)
        self._assert_crop_came_from_the_page(out_bank)

    def test_build_reads_the_nodes_with_mung(self) -> None:
        muscima_dir = self._build_real_release_layout()
        out_bank = Path(self.tmp.name) / "built_bank"
        with mock.patch.object(muscima, "read_nodes_from_file", wraps=read_nodes_from_file) as spy:
            SymbolBank.build(muscima_dir, out_bank)
        self.assertEqual(spy.call_count, 1)
        self.assertTrue(spy.call_args.args[0].endswith("CVC-MUSCIMA_W-03_N-01_D-ideal.xml"))

    def test_build_reports_a_document_without_its_image(self) -> None:
        muscima_dir = self._build_real_release_layout()
        (muscima_dir / "CvcMuscima-Distortions" / "ideal" / "w-03" / "image" / "p001.png").unlink()
        with self.assertRaises(FileNotFoundError) as caught:
            SymbolBank.build(muscima_dir, Path(self.tmp.name) / "built_bank")
        self.assertIn("CVC-MUSCIMA_W-03_N-01_D-ideal", str(caught.exception))
        self.assertIn("w-03/image/p001.png", str(caught.exception))

    def test_build_reports_a_folder_without_annotations(self) -> None:
        empty = Path(self.tmp.name) / "empty"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            SymbolBank.build(empty, Path(self.tmp.name) / "built_bank")

    def test_build_ignores_the_specification_files(self) -> None:
        muscima_dir = self._build_real_release_layout()
        specs = muscima_dir / "v2.0" / "specifications"
        specs.mkdir()
        (specs / "mff-muscima-mlclasses-annot.xml").write_text(
            '<?xml version="1.0"?><NodeClasses/>', encoding="utf-8"
        )
        out_bank = Path(self.tmp.name) / "built_bank"
        SymbolBank.build(muscima_dir, out_bank)
        self._assert_crop_came_from_the_page(out_bank)

    def test_build_also_takes_images_named_like_the_document(self) -> None:
        # the omrdatasettools copy of the images folder: v2.0/data/images/<document>.png
        muscima_dir = Path(self.tmp.name) / "muscima"
        stem = "CVC-MUSCIMA_W-03_N-01_D-ideal"
        self._write_document(
            muscima_dir / "annotations", stem, self._node(1, "noteheadHalf", 10, 20, 5, 4)
        )
        (muscima_dir / "images").mkdir()
        cv2.imwrite(str(muscima_dir / "images" / f"{stem}.png"), self._page())
        out_bank = Path(self.tmp.name) / "built_bank"
        SymbolBank.build(muscima_dir, out_bank)
        self._assert_crop_came_from_the_page(out_bank)

    def test_build_rejects_a_node_outside_its_image(self) -> None:
        muscima_dir = self._build_real_release_layout()
        stem = "CVC-MUSCIMA_W-03_N-01_D-ideal"
        self._write_document(
            muscima_dir / "v2.0" / "data" / "annotations",
            stem,
            self._node(1, "noteheadHalf", 38, 58, 5, 4),
        )
        with self.assertRaises(ValueError):
            SymbolBank.build(muscima_dir, Path(self.tmp.name) / "built_bank")


if __name__ == "__main__":
    unittest.main()
