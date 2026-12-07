import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np

from homr import color_adjust
from homr.circle_of_fifths import strip_naturals
from homr.debug import Debug
from homr.handwritten import read as read_module
from homr.handwritten import staves as real_staves
from homr.handwritten.read import NoStaffFound, find_layout, layout_of
from homr.staff_parsing import prepare_staff_image
from homr.staff_regions import StaffRegions
from tests.test_handwritten_hand import PIANO_XML, SCALE_XML
from training.handwritten import build_set, hand, muscima
from training.handwritten.hand import HandStyle
from training.handwritten.muscima import SymbolBank
from training.handwritten.train import split_by_work, work_of
from training.omr_datasets import verovio_staffs
from training.omr_datasets.convert_lieder import MeasureCutter
from training.omr_datasets.music_xml_parser import music_xml_file_to_tokens
from training.transformer.image_utils import read_crop_info
from training.transformer.training_vocabulary import token_lines_to_str

# Two short chorales with lyrics, so that the build takes seconds
WORKS = ["bach/bwv370.mxl", "bach/bwv353.mxl"]
# The style measured on Bajun's sketches
STYLE = HandStyle(
    unit=102.1875,
    pen=5.0,
    wobble=3.0334,
    spacing_jitter=0.2214,
    slope=1.0487,
    top_drift=1.6237,
    notehead_scale=1.3,
)
# Fragments per work in the tests: enough for both lengths, few enough to be quick
CAP = 8
# Staff space of Bajun's sketches after the reader's resize
READER_UNIT = (74.0, 119.0)
# The build's own step, before any test patches it
_READ_LIKE_THE_READER = build_set._read_like_the_reader


class Recorder:
    """
    Wraps draw_by_hand, find_staves, split_into_staffs and _read_like_the_reader, keeping what
    the build gave to and got from them. The printed crops are read at once: they live in a
    temporary folder of the work.
    """

    def __init__(self) -> None:
        self.pictures: list[Any] = []
        self.found: list[tuple[Any, list[Any]]] = []
        self.split: list[tuple[int, str, str, list[Any]]] = []
        self.crops: list[tuple[Any, Any]] = []
        self.read: list[Any] = []
        # The fragment of each split, as <part>-<first bar>-<bars>: its folder's name
        self.fragments: list[str] = []

    def draw_by_hand(self, *args: Any, **kwargs: Any) -> Any:
        drawing = hand.draw_by_hand(*args, **kwargs)
        self.pictures.append(drawing.picture())
        return drawing

    def find_staves(self, gray: Any) -> list[Any]:
        result = real_staves.find_staves(gray)
        self.found.append((gray.copy(), result))
        return result

    def split_into_staffs(self, *args: Any, **kwargs: Any) -> list[Any]:
        result = verovio_staffs.split_into_staffs(*args, **kwargs)
        self.split.extend(result)
        self.fragments.append(Path(args[0]).parent.name)
        for _part, image, _tokens, _symbols in result:
            self.crops.append((cv2.imread(image, cv2.IMREAD_GRAYSCALE), read_crop_info(image)))
        return result

    def read_like_the_reader(self, picture: Any, *args: Any) -> Any:
        self.read.append(picture.copy())
        return _READ_LIKE_THE_READER(picture, *args)


def _build(
    out: Path, recorder: Recorder | None = None, find: Any = None, extra: list[str] | None = None
) -> dict[str, Any]:
    style_file = out.parent / (out.name + "-style.json")
    STYLE.save(style_file)
    recorder = recorder or Recorder()
    with (
        mock.patch.object(read_module, "find_staves", find or recorder.find_staves),
        mock.patch.object(build_set, "split_into_staffs", recorder.split_into_staffs),
        mock.patch.object(build_set, "draw_by_hand", recorder.draw_by_hand),
        mock.patch.object(build_set, "_read_like_the_reader", recorder.read_like_the_reader),
        mock.patch.object(build_set, "corpus_works", lambda _seed: list(WORKS)),
    ):
        build_set.main(
            [
                "--style",
                str(style_file),
                "--out",
                str(out),
                "--works",
                "2",
                "--seed",
                "1",
                "--fragments-per-work",
                str(CAP),
                *(extra or []),
            ]
        )
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


class TestHandwrittenBuildSet(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]
    out: Path
    recorder: Recorder
    summary: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "set"
        cls.recorder = Recorder()
        cls.summary = _build(cls.out, cls.recorder)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _lines(self) -> list[tuple[Path, Path]]:
        lines = (self.out / "index.txt").read_text(encoding="utf-8").splitlines()
        return [(Path(a), Path(b)) for a, b in (line.split(",") for line in lines)]

    def _names(self) -> list[tuple[str, int, int, int]]:
        """(work, part, first bar from 1, bars) of each sample, from its strip's name."""
        result = []
        for image, _tokens in self._lines():
            work, rest = image.stem.split("-vrv-")
            part, first, bars, _draw = rest.split("-")
            result.append((work, int(part), int(first), int(bars)))
        return result

    def test_builds_index_of_strips_and_tokens(self) -> None:
        lines = self._lines()
        self.assertGreater(len(lines), 0)
        for image, tokens in lines:
            self.assertTrue(image.exists(), image)
            self.assertTrue(tokens.exists(), tokens)
            self.assertEqual(image.parent, (self.out / "strips").resolve())
            self.assertFalse(image.with_suffix(".json").exists())
        self.assertEqual(self.summary["samples"], len(lines))
        self.assertEqual(self.summary["works"], 2)
        self.assertIsNone(self.summary["muscima"])

    def test_summary_counts_every_fragment_once(self) -> None:
        skipped = self.summary["skipped"]
        self.assertEqual(
            set(skipped),
            {
                "not_found",
                "two_found",
                "off_scale",
                "not_five_lines",
                "too_wide",
                "render",
                "grand_staff_parts",
            },
        )
        # One draw a fragment: drawn unless it can't be rendered or doesn't print five lines,
        # read unless it is too wide for the sketch's size
        drawn = self.summary["fragments"] - skipped["render"] - skipped["not_five_lines"]
        self.assertEqual(len(self.recorder.pictures), drawn)
        self.assertEqual(len(self.recorder.read), drawn - skipped["too_wide"])
        self.assertEqual(
            self.summary["samples"]
            + skipped["not_found"]
            + skipped["two_found"]
            + skipped["off_scale"]
            + skipped["not_five_lines"]
            + skipped["too_wide"]
            + skipped["render"],
            self.summary["fragments"],
        )
        self.assertLessEqual(self.summary["fragments"], 2 * CAP)
        # The reader loses some fragments (see the report): the set must still keep a fair share
        self.assertGreaterEqual(self.summary["samples"], 0.3 * self.summary["fragments"])

    def test_fragments_are_one_or_two_bars_of_a_single_staff(self) -> None:
        bars = [count for _work, _part, _first, count in self._names()]
        self.assertEqual(set(bars), {1, 2})
        for _part, _image, _tokens, symbols in self.recorder.split:
            self.assertTrue(symbols[0].rhythm.startswith("clef_"), symbols[0])
            self.assertTrue(symbols[1].rhythm.startswith("keySignature_"), symbols[1])
        self.assertEqual(len(self.recorder.split), self.summary["fragments"])
        for crop, info in self.recorder.crops:
            self.assertEqual(hand._printed_line_count(crop, info), 5)

    def test_label_is_the_work_s_own_tokens_for_those_bars(self) -> None:
        # The label of a fragment equals the tokens of the same bars cut from the whole work by
        # the cutter which labels full staves, beginning with the clef and key in force (and
        # the time signature where that bar declares it)
        checked = 0
        with tempfile.TemporaryDirectory() as tmp:
            voices_of = {}
            for work in WORKS:
                musicxml = build_set._write_musicxml(work, Path(tmp))
                voices_of[musicxml.stem] = music_xml_file_to_tokens(str(musicxml))
            for (work, part, first, count), (_image, tokens) in zip(
                self._names(), self._lines(), strict=True
            ):
                cutter = MeasureCutter(list(voices_of[work][part]))
                if first > 1:
                    cutter.extract_measures(first - 1)
                expected = token_lines_to_str(strip_naturals(cutter.extract_measures(count)))
                self.assertEqual(tokens.read_text(encoding="utf-8"), expected, (work, first))
                checked += 1
        self.assertEqual(checked, self.summary["samples"])

    def test_no_lyrics_or_neighbouring_staves_around_the_staff(self) -> None:
        # Every crop is printed with its staff's own content box (lyrics and other text left
        # out of it): no row of ink, as lyrics or a neighbouring staff would leave, may lie more
        # than one and a half spaces beyond it. A fermata or slur end covers a few columns
        self.assertGreater(len(self.recorder.crops), 0)
        for crop, info in self.recorder.crops:
            space = info["staff_space"]
            top, bottom = info["stems"]
            ink = crop < 200  # noqa: PLR2004
            for band in (ink[: max(0, int(top - 1.5 * space))], ink[int(bottom + 1.5 * space) :]):
                share = band.any(axis=0).sum() / ink.shape[1]
                self.assertLess(share, 0.1)

    def test_staff_space_after_the_reader_resize_is_the_sketches(self) -> None:
        # Every picture the reader finds one staff on, written or skipped as off_scale
        units = []
        for picture in self.recorder.read:
            try:
                layout = layout_of(cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR))
            except NoStaffFound:
                continue
            self.assertEqual(layout.image.shape[1], 1920)
            staves = [s for block in layout.blocks for system in block for s in system.staffs]
            if len(staves) == 1:
                units.append(float(staves[0].average_unit_size))
        self.assertEqual(len(units), self.summary["samples"] + self.summary["skipped"]["off_scale"])
        self.assertLessEqual(self.summary["skipped"]["off_scale"], max(1, 0.1 * len(units)))
        units = [unit for unit in units if READER_UNIT[0] <= unit <= READER_UNIT[1]]
        self.assertEqual(len(units), self.summary["samples"])
        for unit in units:
            self.assertGreaterEqual(unit, READER_UNIT[0])
            self.assertLessEqual(unit, READER_UNIT[1])
        self.assertGreater(max(units) - min(units), 10)

    def test_a_staff_space_outside_the_range_is_skipped(self) -> None:
        reasons = [_READ_LIKE_THE_READER(picture, (1.0, 2.0)) for picture in self.recorder.read]
        found = self.summary["samples"] + self.summary["skipped"]["off_scale"]
        self.assertEqual(reasons.count("off_scale"), found)
        self.assertEqual(set(reasons) - {"not_found", "two_found"}, {"off_scale"})

    def test_pictures_have_white_margins(self) -> None:
        for picture in self.recorder.read:
            ink = np.argwhere(picture < 128)  # noqa: PLR2004
            (y0, x0), (y1, x1) = ink.min(axis=0), ink.max(axis=0)
            height, width = picture.shape
            self.assertGreater(x0, 0.02 * width)
            self.assertLess(x1, 0.98 * width)
            self.assertGreater(y0, 20)
            self.assertLess(y1, height - 20)

    def test_fragments_of_a_work_share_its_prefix(self) -> None:
        # A strip is named <work>-vrv-<part>-<first bar>-<bars>-<draw>, so that the split groups
        # a work's fragments by the name before "-vrv-"
        samples = (self.out / "index.txt").read_text().splitlines()
        for sample in samples:
            self.assertRegex(
                Path(sample.split(",")[0]).stem, r"^bach-bwv3(70|53)-vrv-\d+-\d+-[12]-0$"
            )
        works = {work_of(sample) for sample in samples}
        self.assertTrue(works)
        self.assertLessEqual(works, {"bach-bwv370", "bach-bwv353"})
        two_works = samples + [s.replace("bwv353", "bwv370") for s in samples if "bwv353" in s]
        two_works += [s.replace("bwv370", "bwv353") for s in samples if "bwv370" in s]
        training, validation = split_by_work(two_works, val_share=0.3)
        self.assertGreater(len(validation), 0)
        self.assertGreater(len(training), 0)
        self.assertFalse({work_of(s) for s in training} & {work_of(s) for s in validation})

    def test_strip_is_what_the_reader_sees(self) -> None:
        # The reader's own steps on the picture saved as a file: find_layout resizes it and
        # finds the staves, read_handwritten hands the CLAHE image to read_systems, which
        # dewarps each staff with prepare_staff_image. The first written strip is the first
        # picture on which the reader finds exactly one staff.
        image, _tokens = self._lines()[0]
        expected = None
        for picture in self.recorder.read:
            path = str(self.out / "picture.png")
            cv2.imwrite(path, picture)
            try:
                layout, _shape = find_layout(path)
            except NoStaffFound:
                continue
            systems = [system for block in layout.blocks for system in block]
            staves = [staff for system in systems for staff in system.staffs]
            if len(staves) != 1:
                continue
            if not READER_UNIT[0] <= staves[0].average_unit_size <= READER_UNIT[1]:
                continue  # skipped as off_scale
            expected, _staff, _to_page = prepare_staff_image(
                Debug(layout.image, path, False),
                0,
                staves[0],
                color_adjust.apply_clahe(layout.image),
                regions=StaffRegions(systems),
            )
            break
        assert expected is not None  # noqa: S101
        written = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        assert written is not None  # noqa: S101
        self.assertEqual(written.shape, expected.shape)
        self.assertTrue(np.array_equal(written, expected))


class TestHandwrittenBuildSetJobs(unittest.TestCase):
    def test_jobs_build_the_same_set_as_one_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outs = {}
            for jobs in (1, 2):
                out = Path(tmp) / f"set-{jobs}"
                style_file = Path(tmp) / f"style-{jobs}.json"
                STYLE.save(style_file)
                # Only corpus_works is patched: it runs in the main process, the workers
                # don't see patches
                with mock.patch.object(build_set, "corpus_works", lambda _seed: list(WORKS)):
                    build_set.main(
                        ["--style", str(style_file), "--out", str(out), "--works", "1"]
                        + ["--seed", "1", "--jobs", str(jobs), "--fragments-per-work", "4"]
                    )
                outs[jobs] = out
            one, two = outs[1], outs[2]
            index_one = (one / "index.txt").read_text(encoding="utf-8")
            index_two = (two / "index.txt").read_text(encoding="utf-8")
            self.assertGreater(len(index_one.splitlines()), 0)
            self.assertEqual(
                index_two.replace(str(two.resolve()), "OUT"),
                index_one.replace(str(one.resolve()), "OUT"),
            )
            self.assertEqual(
                (two / "summary.json").read_bytes(), (one / "summary.json").read_bytes()
            )
            files_one = sorted(f.name for f in (one / "strips").iterdir())
            files_two = sorted(f.name for f in (two / "strips").iterdir())
            self.assertEqual(files_two, files_one)
            for name in files_one:
                self.assertEqual(
                    (two / "strips" / name).read_bytes(), (one / "strips" / name).read_bytes(), name
                )

    def test_works_counts_the_first_works_with_staves_and_leaves_nothing_else(self) -> None:
        # The first work renders nothing; with --works 1 and two jobs only the second work's
        # strips are written, and the third work, scheduled or not, leaves no trace
        works = ["no/such/work.mxl", *WORKS]
        with tempfile.TemporaryDirectory() as tmp:
            style_file = Path(tmp) / "style.json"
            STYLE.save(style_file)
            out = Path(tmp) / "set"
            with mock.patch.object(build_set, "corpus_works", lambda _seed: list(works)):
                build_set.main(
                    ["--style", str(style_file), "--out", str(out), "--works", "1"]
                    + ["--seed", "1", "--jobs", "2", "--fragments-per-work", "4"]
                )
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["works"], 1)
            self.assertEqual(summary["skipped"]["render"], 1)
            stems = {f.stem.rsplit("-", 1)[0] for f in (out / "strips").iterdir()}
            lines = (out / "index.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines) * 2, len(list((out / "strips").iterdir())))
            self.assertTrue(all("bwv370" in stem for stem in stems), stems)


def _unswapped(drawing: Any, *_args: Any) -> Any:
    return drawing.picture()


def _dies_on_two(value: int) -> int:
    if value == 2:  # noqa: PLR2004
        os._exit(1)  # a worker crash, not an exception
    return value * 10


class TestOrderedMap(unittest.TestCase):
    def test_results_come_in_task_order_and_a_dead_worker_loses_only_its_task(self) -> None:
        tasks = [(value,) for value in range(6)]
        results = list(build_set.ordered_map(_dies_on_two, tasks, jobs=2))
        self.assertEqual(results, [(0, 0), (1, 10), (2, None), (3, 30), (4, 40), (5, 50)])

    def test_a_worker_dying_while_the_caller_is_busy_loses_only_its_task(self) -> None:
        # The caller takes its time over the first result (as build does writing files), so
        # the pool breaks between two calls, not while a result is awaited
        tasks = [(value,) for value in range(10)]
        results = []
        for row in build_set.ordered_map(_dies_on_two, tasks, jobs=2):
            results.append(row)
            if len(results) == 1:
                time.sleep(3)
        expected = [
            (value, None if value == 2 else value * 10) for value in range(10)
        ]  # noqa: PLR2004
        self.assertEqual(results, expected)


class TestHandwrittenBuildSetSkips(unittest.TestCase):
    def test_unfound_staves_are_skipped_and_counted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            natural = {"not_found": 0, "calls": 0}

            def find(gray: Any) -> list[Any]:
                natural["calls"] += 1
                if natural["calls"] == 1:  # the first picture isn't found
                    return []
                result = real_staves.find_staves(gray)
                natural["not_found"] += not result
                return result

            recorder = Recorder()
            summary = _build(Path(tmp) / "set", recorder, find=find)
            lines = (Path(tmp) / "set" / "index.txt").read_text(encoding="utf-8").splitlines()
            images = {Path(line.split(",")[0]).stem for line in lines}
            skipped = summary["skipped"]
            self.assertEqual(skipped["not_found"], 1 + natural["not_found"])
            self.assertEqual(summary["samples"], len(lines))
            self.assertEqual(
                summary["samples"] + sum(skipped.values()) - skipped["grand_staff_parts"],
                summary["fragments"],
            )
            # The first picture is the first fragment of the first work
            self.assertNotIn(f"bach-bwv370-vrv-{recorder.fragments[0]}-0", images)

    def test_fragments_per_work_are_capped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recorder = Recorder()
            summary = _build(Path(tmp) / "set", recorder, extra=["--fragments-per-work", "2"])
            lines = (Path(tmp) / "set" / "index.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(summary["fragments"], 4)
        self.assertEqual(len(recorder.fragments), 4)
        works = [Path(line.split(",")[0]).stem.split("-vrv-")[0] for line in lines]
        self.assertLessEqual(max(works.count(work) for work in set(works)), 2)
        # The default keeps the set about as large as the full-staff set was: see build_set
        self.assertEqual(build_set.FRAGMENTS_PER_WORK, 120)

    def test_summary_names_the_muscima_bank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(SymbolBank, "load", return_value=SymbolBank({}, "bank.json")),
                mock.patch.object(build_set, "swap_drawing", _unswapped),
            ):
                summary = _build(Path(tmp) / "set", extra=["--muscima", "bank.json"])
            self.assertEqual(summary["muscima"], "bank.json")

    def test_a_bank_without_a_name_is_still_recorded(self) -> None:
        # Calling build() with a bank must never leave "muscima" null, whatever else is passed
        with tempfile.TemporaryDirectory() as tmp:
            style_file = Path(tmp) / "style.json"
            STYLE.save(style_file)
            with (
                mock.patch.object(build_set, "swap_drawing", _unswapped),
                mock.patch.object(build_set, "corpus_works", lambda _seed: list(WORKS[:1])),
            ):
                summary = build_set.build(
                    STYLE, Path(tmp) / "set", SymbolBank({}), works=1, fragments_per_work=2
                )
            self.assertIsNotNone(summary["muscima"])
            self.assertEqual(
                json.loads((Path(tmp) / "set" / "summary.json").read_text())["muscima"],
                summary["muscima"],
            )

    def test_two_staves_found_are_skipped_and_counted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doubled = {"n": 0}

            def find(gray: Any) -> list[Any]:
                result = real_staves.find_staves(gray)
                if len(result) == 1 and doubled["n"] == 0:  # the first staff found is seen twice
                    doubled["n"] += 1
                    return result * 2
                return result

            recorder = Recorder()
            summary = _build(Path(tmp) / "set", recorder, find=find)
            lines = (Path(tmp) / "set" / "index.txt").read_text(encoding="utf-8").splitlines()
            images = {Path(line.split(",")[0]).stem for line in lines}
            skipped = summary["skipped"]
            self.assertEqual(doubled["n"], 1)
            self.assertEqual(skipped["two_found"], 1)
            self.assertEqual(len(images), summary["samples"])
            self.assertEqual(
                summary["samples"] + sum(skipped.values()) - skipped["grand_staff_parts"],
                summary["fragments"],
            )

    def test_grand_staves_are_left_out_and_counted(self) -> None:
        # A violin and a piano: the piano's grand staff would be drawn as one five-line staff
        # with two staves' symbols, so only the violin is built, however the parts are chosen
        violin = SCALE_XML.split('<part id="P1">')[1].split("</part>")[0]
        piano = PIANO_XML.split('<part id="P1">')[1].split("</part>")[0]
        duet = (
            '<score-partwise version="4.0"><part-list>'
            '<score-part id="P1"><part-name>Violin</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part></part-list>'
            f'<part id="P1">{violin}</part><part id="P2">{piano}</part></score-partwise>'
        )

        def write(_work: str, folder: Path) -> Path:
            target = folder / "duet.musicxml"
            target.write_text(duet, encoding="utf-8")
            return target

        with tempfile.TemporaryDirectory() as tmp:
            style_file = Path(tmp) / "style.json"
            STYLE.save(style_file)
            recorder = Recorder()
            with (
                mock.patch.object(build_set, "corpus_works", lambda _seed: ["duet.mxl"]),
                mock.patch.object(build_set, "_write_musicxml", write),
                mock.patch.object(
                    build_set, "choose_parts", lambda _n, staves: set(range(len(staves)))
                ),
                mock.patch.object(build_set, "split_into_staffs", recorder.split_into_staffs),
            ):
                summary = build_set.build(STYLE, Path(tmp) / "set", works=1)
            index = (Path(tmp) / "set" / "index.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(summary["skipped"]["grand_staff_parts"], 1)
            self.assertGreater(len(index), 0)
            parts = {
                Path(line.split(",")[0]).stem.split("-vrv-")[1].split("-")[0] for line in index
            }
            self.assertEqual(parts, {"0"})

    def test_a_swap_leaves_the_staff_lines(self) -> None:
        # The swap works on the symbols alone: even a swap blanking all it is given leaves
        # the hand-drawn staff for the reader
        pictures: list[Any] = []

        def read(picture: Any, *_args: Any) -> str:
            pictures.append(picture)
            return "not_found"

        def blank(page: Any, *_args: Any) -> Any:
            return np.full_like(page, 255)

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(build_set, "corpus_works", lambda _seed: list(WORKS[:1])),
                mock.patch.object(build_set, "_read_like_the_reader", read),
                mock.patch.object(muscima, "swap_symbols", blank),
                mock.patch.object(build_set, "swap_symbols", blank, create=True),
            ):
                build_set.build(
                    STYLE, Path(tmp) / "set", SymbolBank({}, "bank"), works=1, fragments_per_work=4
                )
        self.assertGreater(len(pictures), 0)
        for picture in pictures:
            self.assertEqual(len(real_staves.find_staves(picture)), 1)


if __name__ == "__main__":
    unittest.main()
