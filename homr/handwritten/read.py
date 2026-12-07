"""
Reads a handwritten page: finds the hand-drawn staves, puts them in reading order and hands
them to homr's staff reader, the same way read_page does for staves read from a file.
"""

import json
import os
from dataclasses import dataclass

import cv2

from homr import color_adjust
from homr.debug import Debug
from homr.handwritten.layout import arrange
from homr.handwritten.staves import _ink, find_staves
from homr.handwritten.stems import has_stem, head_filled
from homr.main import PageReading, ProcessingConfig, replace_extension
from homr.model import MultiStaff
from homr.point_mapping import undo_resize
from homr.resize import resize_image
from homr.simple_logging import eprint
from homr.staff_parsing import SystemReading, read_systems
from homr.transformer.configs import Config
from homr.type_definitions import NDArray

STOCK_READER = "stock-617"
READER_FILES = ("encoder.onnx", "decoder.onnx", "encoder_fp16.onnx", "decoder_fp16.onnx")


class NoReaderFound(ValueError):
    def __init__(self, reader_dir: str) -> None:
        super().__init__("No reader at " + reader_dir)


def reader_name(reader_dir: str | None) -> str:
    """The name in the reader's reader.json (the folder's name when it names none); the stock
    models when no folder is given. Raises NoReaderFound unless the folder holds the four ONNX
    files (an fp32 pair for the CPU, an fp16 pair for the GPU) and a readable reader.json,
    which train.py writes last: a folder without it is a run that didn't finish."""
    if reader_dir is None:
        return STOCK_READER
    for name in (*READER_FILES, "reader.json"):
        if not os.path.isfile(os.path.join(reader_dir, name)):
            raise NoReaderFound(reader_dir)
    try:
        with open(os.path.join(reader_dir, "reader.json"), encoding="utf-8") as f:
            info = json.load(f)
    except (OSError, ValueError) as error:
        raise NoReaderFound(reader_dir) from error
    named = info.get("name") if isinstance(info, dict) else None
    if named:
        return str(named)
    return os.path.basename(os.path.abspath(reader_dir))


def use_reader(config: Config, reader_dir: str) -> None:
    """Points homr's transformer at a trained reader: the fp32 pair for the CPU path, the fp16
    pair for the GPU and CoreML paths, which feed float16 inputs and caches."""
    paths = config.filepaths
    paths.encoder_path = os.path.join(reader_dir, "encoder.onnx")
    paths.decoder_path = os.path.join(reader_dir, "decoder.onnx")
    paths.encoder_path_fp16 = os.path.join(reader_dir, "encoder_fp16.onnx")
    paths.decoder_path_fp16 = os.path.join(reader_dir, "decoder_fp16.onnx")


class NoStaffFound(ValueError):
    def __init__(self) -> None:
        super().__init__("No staff found on this picture.")


@dataclass
class HandwrittenLayout:
    image: NDArray  # resized, as the staves' coordinates are
    blocks: list[list[MultiStaff]]

    def summary(self) -> dict:
        return {
            "staves": sum(len(system.staffs) for block in self.blocks for system in block),
            "blocks": len(self.blocks),
            "systems": [[len(system.staffs) for system in block] for block in self.blocks],
        }


def find_layout(image_path: str) -> tuple[HandwrittenLayout, tuple[int, ...]]:
    """The staves of a picture in reading order; raises NoStaffFound when there are none."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Failed to read " + image_path)
    return layout_of(image), image.shape


def layout_of(image: NDArray) -> HandwrittenLayout:
    """
    The staves of a picture as read from its file, in reading order, on the picture resized
    to the reader's width; raises NoStaffFound when there are none.
    """
    image = resize_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image  # noqa: PLR2004
    staves = find_staves(gray)
    if not staves:
        raise NoStaffFound()
    return HandwrittenLayout(image, arrange(staves, gray))


def read_handwritten(
    image_path: str, config: ProcessingConfig, reader_dir: str | None = None
) -> PageReading:
    if reader_dir is not None:
        reader_name(reader_dir)  # checks the folder before anything is read
    eprint("Processing handwritten " + image_path)
    layout, original_shape = find_layout(image_path)
    image = layout.image
    debug = Debug(image, image_path, config.enable_debug)
    try:
        # Systems in reading order: blocks one after another, each top to bottom. homr's
        # repair_systems is left out on purpose: it would force every system to the same
        # number of staves, and a board may hold a melody next to a grand staff
        systems = [system for block in layout.blocks for system in block]
        transformer_config = Config()
        transformer_config.use_gpu_inference = config.transformer_use_gpu
        transformer_config.use_coreml_encoder = config.coreml_encoder
        if reader_dir is not None:
            use_reader(transformer_config, reader_dir)
        readings = read_systems(
            debug,
            systems,
            color_adjust.apply_clahe(image),
            selected_staff=config.selected_staff,
            config=transformer_config,
            page_to_input_image=undo_resize(original_shape, image.shape),
        )
    finally:
        debug.clean_debug_files_from_previous_runs()
    if readings:
        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            mark_stems(readings, systems, _ink(gray), original_shape[1] / image.shape[1])
    return PageReading(replace_extension(image_path, ".musicxml"), "", readings)


def mark_stems(
    readings: list[SystemReading], systems: list[MultiStaff], ink: NDArray, scale: float
) -> None:
    """
    Sets stem and filled on every note symbol from the ink around its head. scale takes the
    staves' unit from the resized picture to the input picture the symbols' coordinates are in.
    """
    for reading, system in zip(readings, systems, strict=False):
        for symbols, staff in zip(reading.staffs, system.staffs, strict=False):
            unit = staff.average_unit_size * scale
            for symbol in symbols:
                if not symbol.rhythm.startswith("note") or symbol.image_coordinates is None:
                    continue
                x, y = symbol.image_coordinates
                symbol.stem = has_stem(ink, x, y, unit)
                symbol.filled = head_filled(ink, x, y, unit)
