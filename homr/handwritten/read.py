"""
Reads a handwritten page: finds the hand-drawn staves, puts them in reading order and hands
them to homr's staff reader, the same way read_page does for staves read from a file.
"""

from dataclasses import dataclass

import cv2

from homr import color_adjust
from homr.debug import Debug
from homr.handwritten.layout import arrange
from homr.handwritten.staves import find_staves
from homr.main import PageReading, ProcessingConfig, replace_extension
from homr.model import MultiStaff
from homr.point_mapping import undo_resize
from homr.resize import resize_image
from homr.simple_logging import eprint
from homr.staff_parsing import read_systems
from homr.transformer.configs import Config
from homr.type_definitions import NDArray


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
    original_shape = image.shape
    image = resize_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image  # noqa: PLR2004
    staves = find_staves(gray)
    if not staves:
        raise NoStaffFound()
    return HandwrittenLayout(image, arrange(staves, gray)), original_shape


def read_handwritten(image_path: str, config: ProcessingConfig) -> PageReading:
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
    return PageReading(replace_extension(image_path, ".musicxml"), "", readings)
