"""
Builds a bank of real handwritten music symbol crops from MUSCIMA++ v2.0 and swaps rendered
noteheads, rests and clefs on a handwritten staff page with crops of the exact same symbol class.
"""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from mung.io import read_nodes_from_file

from homr.type_definitions import NDArray
from training.handwritten.hand import HandDrawing

Box = tuple[float, float, float, float]

CLASS_MAP: dict[str, str] = {
    "noteheadFull": "notehead-full",
    "noteheadHalf": "notehead-half",
    "noteheadWhole": "notehead-whole",
    "restQuarter": "rest-4",
    "restHalf": "rest-2",
    "restWhole": "rest-1",
    "rest8th": "rest-8",
    "rest16th": "rest-16",
    "gClef": "clef-G",
    "fClef": "clef-F",
    "cClef": "clef-C",
}
SUPPORTED_CLASSES = frozenset(CLASS_MAP.values())

# MUSCIMA++ v2.0 names each annotation file after the CVC-MUSCIMA page it annotates:
# CVC-MUSCIMA_W-01_N-10_D-ideal.xml is writer 1, page 10, distortion "ideal". The distortion
# can hold hyphens (staffline-y-variation-v1).
_DOCUMENT = re.compile(r"^CVC-MUSCIMA_W-(\d+)_N-(\d+)_D-(.+)$")

MungNode = tuple[str, int, int, int, int, NDArray]


def _writer_id(writer: int) -> str:
    return f"w{writer:02d}"


def _read_nodes(xml_file: Path) -> list[MungNode]:
    """(class_name, top, left, width, height, mask) of every node of a supported class."""
    result: list[MungNode] = []
    for node in read_nodes_from_file(str(xml_file)):
        if node.class_name not in CLASS_MAP or node.mask is None:
            continue
        result.append(
            (
                str(node.class_name),
                int(node.top),
                int(node.left),
                int(node.width),
                int(node.height),
                np.asarray(node.mask, dtype=np.uint8),
            )
        )
    return result


def _find_image(src: Path, stem: str, writer: int, page: int, distortion: str) -> Path:
    """
    Finds the page an annotation file belongs to. The CVC-MUSCIMA staff removal set (not part
    of MUSCIMA++, it has to be downloaded) holds it as
    <root>/CvcMuscima-Distortions/<distortion>/w-<writer>/image/p<page>.png, the full page with
    its staff lines. Pages copied next to the annotations under the document's name are taken too.
    """
    relative = f"{distortion}/w-{writer:02d}/image/p{page:03d}.png"
    for candidate in sorted(src.rglob(relative)):
        return candidate
    for ext in ("png", "bmp", "tif", "jpg"):
        for candidate in sorted(src.rglob(f"{stem}.{ext}")):
            return candidate
    raise FileNotFoundError(
        f"No image for MUSCIMA++ document {stem} under {src}. MUSCIMA++ does not ship its "
        f"images: download the CVC-MUSCIMA staff removal set (CVCMUSCIMA_SR.zip) and unpack it "
        f"inside {src}, so that {relative} exists."
    )


def _load_image(path: Path) -> NDArray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image {path}")
    # CVC-MUSCIMA's binary pages can be white ink (255) on black (0);
    # normalize so paper is white (255) and ink is dark (0).
    if float(np.mean(img)) < 127.5:
        img = 255 - img
    return img


@dataclass
class SymbolBank:
    crops: dict[str, list[NDArray]] = field(default_factory=dict)
    folder: str | None = None  # where the bank was loaded from: what a built set is licensed by

    @classmethod
    def load(cls, folder: str | Path) -> "SymbolBank":
        root = Path(folder)
        crops: dict[str, list[NDArray]] = {}
        if not root.is_dir():
            return cls(crops, str(folder))
        for kind in sorted(SUPPORTED_CLASSES):
            class_dir = root / kind
            if not class_dir.is_dir():
                continue
            loaded: list[NDArray] = []
            for png in sorted(class_dir.glob("*.png")):
                img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
                if img is not None and img.size > 0:
                    loaded.append(img)
            if loaded:
                crops[kind] = loaded
        return cls(crops, str(folder))

    @classmethod
    def build(cls, muscima_dir: str | Path, folder: str | Path) -> None:
        src = Path(muscima_dir)
        dst = Path(folder)
        documents = [
            (xml_file, match)
            for xml_file in sorted(src.rglob("*.xml"))
            if (match := _DOCUMENT.match(xml_file.stem))
        ]
        if not documents:
            raise FileNotFoundError(
                f"No MUSCIMA++ annotation files (CVC-MUSCIMA_W-<n>_N-<n>_D-<name>.xml) in {src}"
            )
        dst.mkdir(parents=True, exist_ok=True)
        counters: dict[tuple[str, str], int] = {}
        for xml_file, match in documents:
            writer_no, page_no, distortion = int(match[1]), int(match[2]), match[3]
            nodes = _read_nodes(xml_file)
            if not nodes:
                continue
            page_img = _load_image(_find_image(src, xml_file.stem, writer_no, page_no, distortion))
            writer = _writer_id(writer_no)
            for raw_cls, top, left, width, height, mask in nodes:
                target_cls = CLASS_MAP[raw_cls]
                if mask.shape != (height, width) or not np.any(mask > 0):
                    continue
                if (
                    top < 0
                    or left < 0
                    or top + height > page_img.shape[0]
                    or left + width > page_img.shape[1]
                ):
                    raise ValueError(
                        f"{xml_file.name}: {raw_cls} at top={top} left={left} {width}x{height} "
                        f"lies outside its image {page_img.shape[1]}x{page_img.shape[0]}, "
                        "so this is not the page it annotates"
                    )
                crop = np.full((height, width), 255, dtype=np.uint8)
                patch = page_img[top : top + height, left : left + width]
                crop[mask > 0] = np.minimum(patch[mask > 0], 96)

                out_dir = dst / target_cls
                out_dir.mkdir(parents=True, exist_ok=True)
                key = (target_cls, writer)
                idx = counters.get(key, 0)
                counters[key] = idx + 1
                cv2.imwrite(str(out_dir / f"{writer}-{idx}.png"), crop)


def _trim_ink(crop: NDArray) -> NDArray | None:
    ys, xs = np.nonzero(crop < 240)
    if len(ys) == 0:
        return None
    return crop[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def swap_symbols(
    page: NDArray,
    symbols: list[tuple[str, Box]],
    bank: SymbolBank,
    rng: np.random.Generator,
    share: float,
) -> NDArray:
    """
    Replaces about share of supported symbols with a bank crop of the exact same symbol class,
    erasing the original box to white and pasting the bank crop as large as fits in the box,
    centred in it, so that it never reaches over its neighbours. On a hand drawing, use
    swap_drawing: this erases everything in the box, the staff lines too.
    """
    out = page.copy()
    if share <= 0.0:
        return out
    h, w = out.shape[:2]
    for kind, (x0, y0, x1, y1) in symbols:
        if kind not in SUPPORTED_CLASSES:
            continue
        options = bank.crops.get(kind)
        if not options:
            continue
        if share < 1.0 and float(rng.random()) >= share:
            continue

        chosen = options[int(rng.integers(0, len(options)))]
        trimmed = _trim_ink(chosen)
        if trimmed is None:
            continue

        box_h = y1 - y0
        box_w = x1 - x0
        if box_h < 1.0 or box_w < 1.0:
            continue

        ix0 = max(0, int(math.floor(x0)))
        iy0 = max(0, int(math.floor(y0)))
        ix1 = min(w, int(math.ceil(x1)))
        iy1 = min(h, int(math.ceil(y1)))
        out[iy0:iy1, ix0:ix1] = 255

        # As large as fits: the box's height, unless the crop is wider than the box for it
        scale = min(box_h / float(trimmed.shape[0]), box_w / float(trimmed.shape[1]))
        target_h = max(1, min(int(round(trimmed.shape[0] * scale)), int(math.floor(box_h))))
        target_w = max(1, min(int(round(trimmed.shape[1] * scale)), int(math.floor(box_w))))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(trimmed, (target_w, target_h), interpolation=interp)

        # Centred in the box and kept inside it (and the page)
        px0 = min(max(int(round(0.5 * (x0 + x1) - target_w / 2.0)), ix0), ix1 - target_w)
        py0 = min(max(int(round(0.5 * (y0 + y1) - target_h / 2.0)), iy0), iy1 - target_h)
        sx0 = max(0, -px0)
        sy0 = max(0, -py0)
        dx0 = max(0, px0)
        dy0 = max(0, py0)
        copy_w = min(target_w - sx0, w - dx0)
        copy_h = min(target_h - sy0, h - dy0)
        if copy_w > 0 and copy_h > 0:
            roi = out[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w]
            np.minimum(roi, resized[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w], out=roi)
    return out


def swap_drawing(
    drawing: HandDrawing, bank: SymbolBank, rng: np.random.Generator, share: float
) -> NDArray:
    """
    The hand drawing's picture with about share of its symbols swapped by swap_symbols. The
    swap works on the symbol layer alone: it takes away the printed symbol's ink and the new
    symbol lies on the staff and ledger lines, which run on through it as in a drawing.
    """
    return drawing.picture(swap_symbols(drawing.symbols, drawing.boxes, bank, rng, share))
