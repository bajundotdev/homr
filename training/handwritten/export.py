"""
Turns a trained checkpoint (.pth) into a reader's four ONNX files: an fp32 pair for homr's CPU
path and an fp16 pair for its GPU and CoreML paths, which feed float16 inputs and caches:

    python -m training.handwritten.export --checkpoint model.pth --out readers/NAME
"""

import argparse
import os
import tempfile
from pathlib import Path

from training.onnx.convert import convert_decoder, convert_encoder
from training.onnx.quantization import quantization_fp16
from training.onnx.simplify import main as simplify_onnx_model
from training.onnx.split_weights import split_weights


def export_reader(checkpoint: str, out_dir: Path) -> tuple[Path, Path, Path, Path]:
    """
    Converts the checkpoint with homr's own steps (those of training/onnx/main.py's
    tromr_to_onnx), writing encoder.onnx, decoder.onnx, encoder_fp16.onnx and decoder_fp16.onnx
    into out_dir. The converters read their weights from the working directory, so the work
    happens in a temporary one.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    encoder = out_dir / "encoder.onnx"
    decoder = out_dir / "decoder.onnx"
    encoder_fp16 = out_dir / "encoder_fp16.onnx"
    decoder_fp16 = out_dir / "decoder_fp16.onnx"
    checkpoint = os.path.abspath(checkpoint)
    previous = os.getcwd()
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        try:
            split_weights(checkpoint)
            for convert, target, target_fp16 in (
                (convert_encoder, encoder, encoder_fp16),
                (convert_decoder, decoder, decoder_fp16),
            ):
                written = convert(True, str(target))
                if written is None:
                    raise RuntimeError(f"Failed to convert to {target}")
                simplify_onnx_model(written)
                quantization_fp16(written, str(target_fp16))
        finally:
            os.chdir(previous)
    return encoder, decoder, encoder_fp16, decoder_fp16


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    export_reader(args.checkpoint, Path(args.out))


if __name__ == "__main__":
    main()
