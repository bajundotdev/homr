"""python -m homr.handwritten <image> [--staves-only] [--reader DIR]

Writes <image stem>.staves.json with the staves found, and <image stem>.musicxml with the
music read from them (left out with --staves-only). Exits 2 when the picture has no staff
or the reader folder is incomplete: it needs encoder.onnx, decoder.onnx, encoder_fp16.onnx,
decoder_fp16.onnx and reader.json. The staves file names the reader used: its reader.json
name, or stock-617."""

import argparse
import json
import sys

from homr.handwritten.read import (
    NoReaderFound,
    NoStaffFound,
    find_layout,
    read_handwritten,
    reader_name,
)
from homr.main import ProcessingConfig, download_weights, replace_extension, write_page
from homr.music_xml_generator import XmlGeneratorArguments
from homr.onnx_providers import cuda_available, rocm_available
from homr.simple_logging import eprint
from homr.staff_parsing import parts_of_page


def main() -> int:
    parser = argparse.ArgumentParser(prog="homr.handwritten", description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--staves-only", action="store_true", help="only find the staves")
    parser.add_argument(
        "--reader", help="folder with a trained reader (four ONNX files and reader.json)"
    )
    args = parser.parse_args()
    try:
        name = reader_name(args.reader)
        layout, _ = find_layout(args.image)
        with open(replace_extension(args.image, ".staves.json"), "w", encoding="utf-8") as f:
            json.dump({**layout.summary(), "reader": name}, f)
        if args.staves_only:
            return 0
        use_gpu = cuda_available() or rocm_available()
        if args.reader is None:
            download_weights(False, use_gpu, coreml_encoder=False)
        config = ProcessingConfig(False, False, False, False, -1, use_gpu, False, False, False)
        page = read_handwritten(args.image, config, args.reader)
        write_page(page, parts_of_page(page.systems), XmlGeneratorArguments(confidence=True))
    except (NoStaffFound, NoReaderFound) as error:
        eprint(str(error))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
