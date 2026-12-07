"""
Builds a synthetic set of handwritten staves from the public-domain scores of the music21 corpus.

Every picture is a short fragment, as Bajun sketches one: one or two bars of a single staff,
beginning with the clef and key signature (and the time signature where the bar declares one,
as print shows it at the start of a piece), without lyrics or other text. Each fragment is cut
from the work's MusicXML as a score of its own (fragments.cut_fragment), which Verovio draws in
the Petaluma font with a sketch's tight note spacing and whose own tokens are the label, so the
picture and the label come from the same bars. Only parts on a single staff are used: a grand
staff would be redrawn as one five-line staff carrying both staves' symbols. At most
--fragments-per-work fragments of a work are drawn, picked at random.

Each fragment is redrawn in the measured hand style, a share of its symbols is swapped for
MUSCIMA++ ones if a bank is given (under the hand-drawn staff and ledger lines, which run on
through them), and the drawing is laid on white paper sized so that, after the reader resizes
the picture to its width, the staff space is that of the sketches (74 to 119 px). The picture
is then run through the same steps as the reader's: resize it, find the staff, dewarp and canvas
it. The strip is what the transformer sees, with the fragment's tokens as its label.

    python -m training.handwritten.build_set --style STYLE.json --out DIR \
        [--muscima BANK] [--works N] [--seed S] [--jobs N] [--fragments-per-work N]

With --jobs, works are built side by side in worker processes; the set is the same as with one
job, as every work's fragments and every sample's draw are seeded by the work, fragment and
draw, and the works' results are put together in corpus order.
"""

import argparse
import json
import math
import multiprocessing
import random
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from music21 import corpus

from homr import color_adjust
from homr.debug import Debug
from homr.handwritten.read import NoStaffFound, layout_of
from homr.resize import calc_target_image_size
from homr.simple_logging import eprint
from homr.staff_parsing import prepare_staff_image
from homr.staff_regions import StaffRegions
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray
from training.handwritten.fragments import cut_fragment, plan_fragments
from training.handwritten.hand import HandStyle, NotFiveLines, draw_by_hand, vary
from training.handwritten.muscima import SymbolBank, swap_drawing
from training.omr_datasets.convert_lieder import get_svg_voice_count
from training.omr_datasets.music_xml_parser import music_xml_file_to_tokens
from training.omr_datasets.verovio_staffs import (
    choose_parts,
    has_multi_measure_rests,
    split_into_staffs,
)
from training.transformer.image_utils import read_crop_info
from training.transformer.training_vocabulary import token_lines_to_str

FONT = "Petaluma"
# Each fragment is drawn once: a work has many more bars than staves, so new bars teach more
# than a second draw of the same ones
DRAWS_PER_FRAGMENT = 1
SWAP_SHARE = 0.5
# The cap keeps the set about as large as the full-staff set was. On the first 120 works of seed 1,
# the 102 which gave staves gave 3,176 full-staff pictures (two draws a staff), about 2,780
# samples at the 87 % the reader kept on the ROG. min(fragments, 120) over the same works is
# 4,245 fragments, about 2,800 samples at the 66 % of fragments the reader keeps at the
# sketches' size (2 works, fake bank); a lower cap would shrink the set, as the reader loses
# more of the large pictures
FRAGMENTS_PER_WORK = 120
# Bajun's sketches reach the reader at a staff space of 74 to 119 px, after resize_image's width
READER_UNIT = (74.0, 119.0)
# The staff space aimed at, a little inside READER_UNIT: the reader measures the drawn staff
# within about 2 % of _drawn_unit, and a picture it measures outside READER_UNIT is skipped
AIMED_UNIT = (76.0, 117.0)
READER_WIDTH = calc_target_image_size(1, 1)[0]
# The staff space at the reader is the style's, varied by this factor (and kept in READER_UNIT)
UNIT_JITTER = (0.7, 1.2)
# Share of the picture's width which the drawing takes, as on the sketches (74 and 86 %)
DRAWING_SHARE = (0.45, 0.92)
# A drawing too wide for its staff space is squeezed sideways, down to this factor; any wider
# and the fragment is skipped as too_wide
MIN_SQUEEZE = 0.7
# White paper above and below the drawing's ink, in staff spaces
MARGIN_SPACES = (1.0, 3.0)
# Verovio's note spacing for a fragment: tighter than print (0.25 and 0.6), as a sketch is
SPACING_LINEAR = (0.1, 0.2)
SPACING_NON_LINEAR = (0.5, 0.6)
_SCORE_SUFFIXES = (".mxl", ".xml", ".musicxml")
# Why a fragment or sample is left out. not_found, two_found, off_scale, not_five_lines and
# too_wide count fragments (the reader finds no staff or two, or one whose staff space is outside
# READER_UNIT; handwrite refuses a crop which doesn't print five lines; the drawing is too wide
# for a sketch's staff space), render counts works Verovio
# couldn't draw and fragments which couldn't be cut, drawn or read, and grand_staff_parts counts
# the grand-staff parts which the part choice picked and which are left out, one per part.
SKIP_REASONS = (
    "not_found",
    "two_found",
    "off_scale",
    "not_five_lines",
    "too_wide",
    "render",
    "grand_staff_parts",
)


def corpus_works(seed: int) -> list[str]:
    """The MusicXML works of the local music21 corpus, in an order which the seed fixes."""
    sources = {str(m.sourcePath) for m in corpus.search("")}
    paths = sorted(path for path in sources if path.endswith(_SCORE_SUFFIXES))
    random.Random(seed).shuffle(paths)
    return paths


def _write_musicxml(work: str, folder: Path) -> Path:
    name = work.rsplit(".", 1)[0].replace("/", "-").replace(".", "-")
    target = folder / (name + ".musicxml")
    corpus.parse(work).write("musicxml", fp=str(target))
    return target


@dataclass
class Fragment:
    """A fragment drawn by Verovio: its bars, the printed crop and the tokens of its bars."""

    part: int
    start: int  # the first bar, 0 for the work's first
    count: int
    image: str
    symbols: list[EncodedSymbol]


@dataclass
class WorkResult:
    """What one work gives the set: its samples are written only if the work is kept."""

    rendered: bool  # False when the work gave no fragment: it is skipped and doesn't count
    fragments: int = 0
    skipped: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SKIP_REASONS, 0))
    # (name, strip as PNG, tokens) in the order of the work's fragments and draws
    samples: list[tuple[str, bytes, str]] = field(default_factory=list)


def build(  # noqa: PLR0913
    style: HandStyle,
    out: Path,
    bank: SymbolBank | None = None,
    works: int | None = None,
    seed: int = 0,
    jobs: int = 1,
    fragments_per_work: int = FRAGMENTS_PER_WORK,
) -> dict:
    strips = out / "strips"
    strips.mkdir(parents=True, exist_ok=True)
    skipped = dict.fromkeys(SKIP_REASONS, 0)
    lines: list[str] = []
    used = 0
    fragments = 0
    tasks = list(enumerate(corpus_works(seed)))
    results = _in_corpus_order(tasks, style, seed, bank, jobs, fragments_per_work)
    try:
        for _work_index, _work, result in results if works != 0 else ():
            if result is not None:
                skipped["grand_staff_parts"] += result.skipped["grand_staff_parts"]
            if result is None or not result.rendered:
                skipped["render"] += 1
                continue
            used += 1
            fragments += result.fragments
            for reason, count in result.skipped.items():
                if reason != "grand_staff_parts":  # counted above, for works without a staff too
                    skipped[reason] += count
            for name, png, tokens in result.samples:
                image_path = strips / (name + ".png")
                tokens_path = strips / (name + ".tokens")
                image_path.write_bytes(png)
                tokens_path.write_text(tokens, encoding="utf-8")
                lines.append(f"{image_path.resolve()},{tokens_path.resolve()}\n")
            if works is not None and used >= works:
                break  # before the next work is waited for or, with one job, built
    finally:
        results.close()  # stops the workers of works that are no longer needed
    (out / "index.txt").write_text("".join(lines), encoding="utf-8")
    summary = {
        "works": used,
        "fragments": fragments,
        "samples": len(lines),
        "skipped": skipped,
        # The bank's folder, or null without a bank: it decides the licence of a trained reader
        "muscima": None if bank is None else (bank.folder or "unknown bank"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_work(  # noqa: PLR0913
    work_index: int,
    work: str,
    style: HandStyle,
    seed: int,
    bank: SymbolBank | None,
    fragments_per_work: int = FRAGMENTS_PER_WORK,
) -> WorkResult:
    """Cuts a work into fragments and draws them by hand; nothing is written to the set."""
    result = WorkResult(rendered=False)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            name, fragments, result.skipped["grand_staff_parts"], failed = _render_fragments(
                work, Path(tmp), np.random.default_rng([seed, work_index]), fragments_per_work
            )
        except Exception as e:  # noqa: BLE001 - one broken work must not stop the set
            eprint("Skipping", work, e)
            return result
        if not fragments:
            return result
        result.rendered = True
        result.fragments = len(fragments) + failed
        result.skipped["render"] += failed
        for number, fragment in enumerate(fragments):
            crop = cv2.imread(fragment.image, cv2.IMREAD_GRAYSCALE)
            info = read_crop_info(fragment.image)
            if crop is None or info is None:
                result.skipped["render"] += 1
                continue
            for draw in range(DRAWS_PER_FRAGMENT):
                rng = np.random.default_rng([seed, work_index, number, draw])
                varied = vary(style, rng)
                try:
                    drawing = draw_by_hand(crop, info, varied, rng)
                except NotFiveLines as e:
                    eprint("Skipping", fragment.image, e)
                    result.skipped["not_five_lines"] += 1
                    continue
                if bank is not None:
                    picture = swap_drawing(drawing, bank, rng, SWAP_SHARE)
                else:
                    picture = drawing.picture()
                unit = _drawn_unit(drawing.lines) or varied.unit
                sketch = _lay_on_paper(picture, unit, style, rng)
                if isinstance(sketch, str):
                    result.skipped[sketch] += 1
                    continue
                strip = _read_like_the_reader(sketch, READER_UNIT)
                if isinstance(strip, str):
                    result.skipped[strip] += 1
                    continue
                ok, png = cv2.imencode(".png", strip)
                if not ok:
                    result.skipped["render"] += 1
                    continue
                sample = f"{name}-vrv-{fragment.part}-{fragment.start + 1}-{fragment.count}-{draw}"
                result.samples.append((sample, png.tobytes(), token_lines_to_str(fragment.symbols)))
    return result


def _render_fragments(
    work: str, folder: Path, rng: np.random.Generator, fragments_per_work: int
) -> tuple[str, list[Fragment], int, int]:
    """
    (name, fragments, grand-staff parts, failed fragments) of a work: its name for the strips,
    the fragments of its chosen single-staff parts which Verovio drew as one staff (in the order
    of the parts and bars, at most fragments_per_work of them, picked with the rng), the number
    of chosen grand-staff parts left out (split_into_staffs crops a grand staff's two staves as
    one picture, which a hand staff of five lines can't carry) and the number of picked
    fragments which couldn't be cut, tokenised or drawn as one staff.
    """
    musicxml = _write_musicxml(work, folder)
    voices = music_xml_file_to_tokens(str(musicxml))
    staves_per_part = [get_svg_voice_count(voice) for voice in voices]
    chosen = choose_parts(musicxml.stem, staves_per_part)
    parts = {part for part in chosen if staves_per_part[part] == 1}
    grand_staves = len(chosen) - len(parts)
    if not parts or not voices or has_multi_measure_rests(str(musicxml)):
        return musicxml.stem, [], grand_staves, 0
    root = ET.parse(musicxml).getroot()  # noqa: S314 - written by music21 just now
    part_elements = root.findall("part")
    planned = [
        (part, start, count)
        for part in sorted(parts)
        for start, count in plan_fragments(len(part_elements[part].findall("measure")), rng)
    ]
    if len(planned) > fragments_per_work:
        picked = np.sort(rng.choice(len(planned), fragments_per_work, replace=False))
        planned = [planned[int(i)] for i in picked]
    fragments: list[Fragment] = []
    failed = 0
    for part, start, count in planned:
        options = {
            "spacingLinear": float(rng.uniform(*SPACING_LINEAR)),
            "spacingNonLinear": float(rng.uniform(*SPACING_NON_LINEAR)),
        }
        own = folder / f"{part}-{start + 1}-{count}"
        own.mkdir()
        fragment_file = own / musicxml.name
        try:
            fragment_file.write_text(cut_fragment(root, part, start, count), encoding="utf-8")
            staffs = split_into_staffs(
                str(fragment_file),
                music_xml_file_to_tokens(str(fragment_file)),
                [1],
                {0},
                False,
                str(own),
                font=FONT,
                options=options,
            )
        except Exception as e:  # noqa: BLE001 - one odd fragment must not stop the work
            eprint("Skipping", fragment_file, e)
            failed += 1
            continue
        if len(staffs) != 1:
            failed += 1
            continue
        _part, image, _tokens, symbols = staffs[0]
        fragments.append(Fragment(part, start, count, image, symbols))
    return musicxml.stem, fragments, grand_staves, failed


def _drawn_unit(lines: NDArray) -> float | None:
    """
    The staff space of a hand-drawn line layer as the reader measures it: the median over
    columns of a quarter of the distance from the top line to the bottom one, from the columns
    which cross exactly five lines (not a ledger line). None if no column does.
    """
    dark = lines < 128  # noqa: PLR2004 - half ink
    columns = np.flatnonzero(dark.any(axis=0))
    if len(columns) == 0:
        return None
    left, right = columns[0], columns[-1]
    units = []
    for x in np.linspace(left + 0.1 * (right - left), right - 0.1 * (right - left), 41):
        rows = np.flatnonzero(dark[:, int(x)])
        if len(rows) == 0:
            continue
        runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
        if len(runs) == 5:  # noqa: PLR2004
            units.append((runs[-1].mean() - runs[0].mean()) / 4)
    return float(np.median(units)) if units else None


def _lay_on_paper(
    picture: NDArray, unit: float, style: HandStyle, rng: np.random.Generator
) -> NDArray | str:
    """
    The drawing's ink on white paper, as a photographed sketch: the paper's width is chosen so
    that the reader, resizing it to READER_WIDTH, sees a staff space drawn from the style's
    with jitter and within AIMED_UNIT, and the drawing takes DRAWING_SHARE of it. A drawing too
    wide for that is squeezed sideways, down to MIN_SQUEEZE; "too_wide" if that isn't enough.
    """
    ink = np.argwhere(picture < 200)  # noqa: PLR2004 - any ink
    if len(ink) == 0:
        return picture
    (y0, x0), (y1, x1) = ink.min(axis=0), ink.max(axis=0)
    drawing = picture[y0 : y1 + 1, x0 : x1 + 1]
    width = drawing.shape[1]
    lowest, highest = AIMED_UNIT
    target = float(np.clip(style.unit * rng.uniform(*UNIT_JITTER), lowest, highest))
    # The staff space at which the drawing takes the most or the least of the paper
    widest = unit * READER_WIDTH * DRAWING_SHARE[1] / width
    narrowest = unit * READER_WIDTH * DRAWING_SHARE[0] / width
    target = max(target, min(narrowest, highest))
    squeeze = min(1.0, widest / target)
    if squeeze < MIN_SQUEEZE:
        target = max(lowest, widest / MIN_SQUEEZE)
        squeeze = min(1.0, widest / target)
        if squeeze < MIN_SQUEEZE - 1e-9:
            return "too_wide"
    if squeeze < 1.0:
        squeezed = max(1, math.floor(width * squeeze))
        drawing = cv2.resize(drawing, (squeezed, drawing.shape[0]), interpolation=cv2.INTER_AREA)
        width = squeezed
    paper_width = max(width, round(unit * READER_WIDTH / target))
    left = round(rng.uniform(0.2, 0.8) * (paper_width - width))
    top = round(rng.uniform(*MARGIN_SPACES) * unit)
    bottom = round(rng.uniform(*MARGIN_SPACES) * unit)
    paper = np.full((top + drawing.shape[0] + bottom, paper_width), 255, dtype=np.uint8)
    paper[top : top + drawing.shape[0], left : left + width] = drawing
    return paper


# The bank of a worker process, loaded once per worker by _start_worker
_worker_bank: SymbolBank | None = None


def _start_worker(bank: SymbolBank | None) -> None:
    global _worker_bank  # noqa: PLW0603 - one bank per worker process
    _worker_bank = bank
    # The workers are the parallelism: OpenCV's own threads in each would fight over the cores
    cv2.setNumThreads(1)


def _build_work_in_worker(
    work_index: int, work: str, style: HandStyle, seed: int, fragments_per_work: int
) -> WorkResult:
    return build_work(work_index, work, style, seed, _worker_bank, fragments_per_work)


def _in_corpus_order(
    tasks: list[tuple[int, str]],
    style: HandStyle,
    seed: int,
    bank: SymbolBank | None,
    jobs: int,
    fragments_per_work: int = FRAGMENTS_PER_WORK,
) -> Generator[tuple[int, str, WorkResult | None], None, None]:
    """(work_index, work, result) of the works in corpus order, built by jobs processes."""
    if jobs <= 1:
        for work_index, work in tasks:
            yield (
                work_index,
                work,
                build_work(work_index, work, style, seed, bank, fragments_per_work),
            )
        return
    for work_index, work, *_rest, result in ordered_map(
        _build_work_in_worker,
        [(i, w, style, seed, fragments_per_work) for i, w in tasks],
        jobs,
        _start_worker,
        (bank,),
    ):
        yield work_index, work, result


def ordered_map(
    function: Callable[..., Any],
    tasks: list[tuple[Any, ...]],
    jobs: int,
    initializer: Callable[..., None] | None = None,
    initargs: tuple[Any, ...] = (),
) -> Iterator[tuple[Any, ...]]:
    """
    (*task, function(*task)) for each task in the order of tasks, run by jobs worker processes
    ahead of the caller by at most 2 * jobs tasks. A task whose worker process dies gives None
    in place of a result. Whenever the pool breaks, whether a result is awaited or not, the
    results already made are kept and the unfinished tasks go to a new pool, so no other task
    is lost. Closing the iterator stops the workers, without waiting for the tasks they are
    running.
    """
    context = multiprocessing.get_context("spawn")

    def new_pool(workers: int) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            workers, mp_context=context, initializer=initializer, initargs=initargs
        )

    def submit(pool: ProcessPoolExecutor, index: int) -> Future:
        """The task's future; one that failed as broken when the pool is already broken."""
        try:
            return pool.submit(function, *tasks[index])
        except BrokenProcessPool as e:
            failed: Future = Future()
            failed.set_exception(e)
            return failed

    def broken(future: Future) -> bool:
        return future.done() and isinstance(future.exception(), BrokenProcessPool)

    def restart(pool: ProcessPoolExecutor) -> ProcessPoolExecutor:
        """A new pool running every unfinished or broken task; finished results are kept."""
        _stop_now(pool)
        fresh = new_pool(jobs)
        for index, future in running.items():
            if not future.done() or broken(future):
                running[index] = submit(fresh, index)
        return fresh

    def alone(index: int) -> Any:
        """The task run in a pool of its own; None if its worker dies there too."""
        single = new_pool(1)
        try:
            return single.submit(function, *tasks[index]).result()
        except BrokenProcessPool:
            eprint("A worker died on", tasks[index][:2])
            return None
        finally:
            _stop_now(single)

    pool = new_pool(jobs)
    running: dict[int, Future] = {}
    submitted = 0
    try:
        for k, task in enumerate(tasks):
            while submitted < len(tasks) and submitted < k + 2 * jobs:
                running[submitted] = submit(pool, submitted)
                if broken(running[submitted]):  # the pool broke while the caller was busy
                    pool = restart(pool)
                submitted += 1
            future = running.pop(k)
            try:
                result = future.result()
            except BrokenProcessPool:
                # Some worker died: run this task alone to see whether it was the one
                result = alone(k)
                pool = restart(pool)
            yield (*task, result)
    finally:
        if running:
            _stop_now(pool)  # closed early: tasks still running aren't needed
        else:
            pool.shutdown()


def _stop_now(pool: ProcessPoolExecutor) -> None:
    """Stops a pool without waiting for the tasks its workers are running."""
    if hasattr(pool, "terminate_workers"):  # Python 3.14 and later
        pool.terminate_workers()
        return
    # Before 3.14 shutdown waits for running tasks, or leaves them running; end them instead
    processes = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        process.terminate()
    for process in processes:
        process.join()


def _read_like_the_reader(
    picture: np.ndarray, units: tuple[float, float] | None = None
) -> np.ndarray | str:
    """
    The picture as the transformer gets it from read_handwritten: resized and searched for
    staves by the reader's layout_of, as if read from a file, and the staff dewarped on the
    canvas by prepare_staff_image from the CLAHE image, as read_systems does. The reason as a
    string ("not_found" or "two_found") when the picture doesn't hold exactly one staff, or
    "off_scale" when units are given and the staff space the reader finds is outside them.
    """
    try:
        layout = layout_of(cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR))
    except NoStaffFound:
        return "not_found"
    systems = [system for block in layout.blocks for system in block]
    found = [staff for system in systems for staff in system.staffs]
    if len(found) > 1:
        return "two_found"
    if units is not None and not units[0] <= found[0].average_unit_size <= units[1]:
        return "off_scale"
    strip, _staff, _to_page = prepare_staff_image(
        Debug(layout.image, "", False),
        0,
        found[0],
        color_adjust.apply_clahe(layout.image),
        regions=StaffRegions(systems),
    )
    return strip


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--style", required=True, help="style.json from measure_style")
    parser.add_argument("--out", required=True, help="folder for strips, index.txt, summary.json")
    parser.add_argument("--muscima", help="symbol bank built by SymbolBank.build")
    parser.add_argument("--works", type=int, help="number of works to use, default all usable")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1, help="works built side by side, default 1")
    parser.add_argument(
        "--fragments-per-work",
        type=int,
        default=FRAGMENTS_PER_WORK,
        help=f"fragments drawn of a work at most, default {FRAGMENTS_PER_WORK}",
    )
    args = parser.parse_args(argv)
    bank = SymbolBank.load(args.muscima) if args.muscima else None
    summary = build(
        HandStyle.load(args.style),
        Path(args.out),
        bank,
        works=args.works,
        seed=args.seed,
        jobs=args.jobs,
        fragments_per_work=args.fragments_per_work,
    )
    eprint(json.dumps(summary))


if __name__ == "__main__":
    main()
