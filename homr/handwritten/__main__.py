"""python -m homr.handwritten <image> [--staves-only]

Writes <image stem>.staves.json with the staves found, and <image stem>.musicxml with the
music read from them (left out with --staves-only). Exits 2 when the picture has no staff."""

import argparse
import json
import sys

from homr.handwritten.read import NoStaffFound, find_layout, read_handwritten
from homr.main import ProcessingConfig, download_weights, replace_extension, write_page
from homr.music_xml_generator import XmlGeneratorArguments
from homr.onnx_providers import cuda_available, rocm_available
from homr.simple_logging import eprint
from homr.staff_parsing import parts_of_page


def main() -> int:
    parser = argparse.ArgumentParser(prog="homr.handwritten", description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--staves-only", action="store_true", help="only find the staves")
    args = parser.parse_args()
    try:
        layout, _ = find_layout(args.image)
        with open(replace_extension(args.image, ".staves.json"), "w", encoding="utf-8") as f:
            json.dump(layout.summary(), f)
        if args.staves_only:
            return 0
        use_gpu = cuda_available() or rocm_available()
        download_weights(segnet_use_gpu=False, transformer_use_gpu=use_gpu, coreml_encoder=False)
        config = ProcessingConfig(False, False, False, False, -1, use_gpu, False, False, False)
        page = read_handwritten(args.image, config)
        write_page(page, parts_of_page(page.systems), XmlGeneratorArguments())
    except NoStaffFound as error:
        eprint(str(error))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
