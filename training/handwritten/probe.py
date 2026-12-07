"""
Measures how fast and how memory hungry one training step is on this GPU:

    python -m training.handwritten.probe --batch 8 [--steps 50] [--index INDEX | --seq-len 256] \
        [--gpu-reserve-gb 2]

--index sets the sequence length to what the set's long strips need (the 99th percentile of its
token lengths, as collate_trimmed pads them). The peak is the memory torch reserved plus an
estimate of the CUDA context, and the probe recommends a batch only when
peak + 1 GB <= free - reserve, the reserve being what train.py leaves the live app.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from homr.staff_parsing import get_tr_omr_canvas_size
from homr.transformer.configs import Config
from training.architecture.transformer.tromr_arch import load_model
from training.handwritten.precision import native_bf16, precision_flags
from training.transformer.data_loader import SEQ_LEN_MULTIPLE
from training.transformer.training_vocabulary import read_tokens

WARMUP_STEPS = 3
LABEL_NAMES = ["rhythms", "pitchs", "lifts", "articulations", "slurs", "positions"]
# The CUDA context (kernels, cuDNN/cuBLAS workspaces) sits outside torch's allocator; about
# 0.5 GB on recent drivers. An estimate: nvidia-smi shows the real figure during a run
CONTEXT_OVERHEAD_GB = 0.5
HEADROOM_GB = 1.0
GB = 1024**3


def seq_len_of_index(index: Path, percentile: float = 99) -> int:
    """
    The sequence length a batch of the set's long strips is padded to: the percentile of its
    token counts plus BOS and EOS, rounded up to SEQ_LEN_MULTIPLE as collate_trimmed does,
    and no longer than the model's max_seq_len.
    """
    lengths = []
    for line in index.read_text(encoding="utf-8").splitlines():
        if line.strip():
            lengths.append(len(read_tokens(line.strip().split(",")[1])))
    if not lengths:
        raise ValueError(f"No samples in {index}")
    longest = int(np.percentile(lengths, percentile, method="higher")) + 2
    rounded = math.ceil(longest / SEQ_LEN_MULTIPLE) * SEQ_LEN_MULTIPLE
    return min(rounded, Config().max_seq_len)


def recommend(peak_gb: float, free_gb: float, reserve_gb: float) -> dict[str, Any]:
    """Whether the probed batch fits beside the live app: peak + 1 GB <= free - reserve."""
    budget = free_gb - reserve_gb
    fits = peak_gb + HEADROOM_GB <= budget
    return {
        "rule": "peak + 1 GB <= free - reserve",
        "budget_gb": round(budget, 3),
        "fits": fits,
        "recommendation": (
            f"use this batch: {peak_gb:.2f} + {HEADROOM_GB:.0f} <= {budget:.2f} GB"
            if fits
            else f"use a smaller batch: {peak_gb:.2f} + {HEADROOM_GB:.0f} > {budget:.2f} GB"
        ),
    }


def make_batch(config: Config, batch: int, seq_len: int, device: torch.device) -> dict[str, Any]:
    width, height = (int(v) for v in get_tr_omr_canvas_size((config.max_height, config.max_width)))
    sizes = {
        "rhythms": config.num_rhythm_tokens,
        "pitchs": config.num_pitch_tokens,
        "lifts": config.num_lift_tokens,
        "articulations": config.num_articulation_tokens,
        "slurs": config.num_slur_tokens,
        "positions": config.num_position_tokens,
    }
    result: dict[str, Any] = {
        "inputs": torch.rand(batch, config.channels, height, width, device=device),
        "mask": torch.ones(batch, seq_len, dtype=torch.long, device=device),
    }
    for name in LABEL_NAMES:
        result[name] = torch.randint(3, sizes[name], (batch, seq_len), device=device)
    return result


def probe(batch: int, steps: int, seq_len: int, reserve_gb: float) -> dict[str, Any]:
    device = torch.device("cuda")
    free_at_start, _total = torch.cuda.mem_get_info()  # creates the context first
    flags = precision_flags(native_bf16())
    dtype = torch.bfloat16 if flags["bf16"] else torch.float16
    config = Config()
    model = load_model(config)
    for param in model.parameters():
        param.requires_grad = True  # the encoder is unfrozen too
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.05, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=flags["fp16"])
    data = make_batch(config, batch, seq_len, device)

    torch.cuda.reset_peak_memory_stats()
    started = 0.0
    for step in range(WARMUP_STEPS + steps):
        if step == WARMUP_STEPS:
            torch.cuda.synchronize()
            started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            loss = model(**data)["loss"]
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    reserved_gb = torch.cuda.max_memory_reserved() / GB
    peak_gb = reserved_gb + CONTEXT_OVERHEAD_GB
    free_gb = free_at_start / GB + CONTEXT_OVERHEAD_GB  # the context was made before measuring
    return {
        "batch": batch,
        "steps": steps,
        "seq_len": seq_len,
        "precision": "bf16" if flags["bf16"] else "fp16",
        "seconds_per_step": round(elapsed / steps, 4),
        "allocated_gb": round(torch.cuda.max_memory_allocated() / GB, 3),
        "reserved_gb": round(reserved_gb, 3),
        "context_estimate_gb": CONTEXT_OVERHEAD_GB,
        "peak_gb": round(peak_gb, 3),
        "free_gb": round(free_gb, 3),
        "reserve_gb": reserve_gb,
        **recommend(peak_gb, free_gb, reserve_gb),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Time training steps on random data")
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--steps", type=int, default=50)
    lengths = parser.add_mutually_exclusive_group()
    lengths.add_argument("--seq-len", type=int, default=256)
    lengths.add_argument(
        "--index", type=Path, help="take --seq-len from the set: its 99th-percentile tokens"
    )
    parser.add_argument(
        "--gpu-reserve-gb", type=float, default=2.0, help="GPU memory left to the live app"
    )
    args = parser.parse_args(argv)
    seq_len = seq_len_of_index(args.index) if args.index else args.seq_len
    np.random.seed(0)
    torch.manual_seed(0)
    print(json.dumps(probe(args.batch, args.steps, seq_len, args.gpu_reserve_gb)))  # noqa: T201


if __name__ == "__main__":
    main()
