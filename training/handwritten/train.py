"""
Fine-tunes the staff reader (checkpoint 617) on handwritten strips and exports the result as a
named reader:

    python -m training.handwritten.train --index INDEX --name NAME [--hours 3] [--batch 8] \
        [--epochs 15] [--gpu-reserve-gb 2]

The reader lands in $HANDWRITTEN_HOME/readers/NAME (encoder.onnx, decoder.onnx,
encoder_fp16.onnx, decoder_fp16.onnx, then reader.json last, which marks the reader complete)
and the logs and checkpoints in $HANDWRITTEN_HOME/runs/NAME. HANDWRITTEN_HOME defaults to
~/handwritten; only this command reads it (homr.handwritten --reader takes a folder, and
build_set and probe take explicit paths).

A run refuses to start with less than 6 GB of free GPU memory, caps itself so that
--gpu-reserve-gb of the memory free at its start stays free for the live app on the same card,
and stops after --hours (the best epoch so far is kept). Validation takes whole works (all the
staves and draws of a piece), so no staff is drawn on both sides of the split.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import torch
from transformers import (
    EarlyStoppingCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from homr.simple_logging import eprint
from homr.transformer.configs import Config
from training.architecture.transformer.tromr_arch import load_model
from training.handwritten.export import export_reader
from training.handwritten.precision import native_bf16, precision_flags
from training.transformer.data_loader import (
    DataLoader,
    _filter_valid_samples,
    collate_trimmed,
    label_names,
)
from training.transformer.distribute import Distribute
from training.transformer.metrics import HomrTrainer

MIN_FREE_GPU_GB = 6
EFFECTIVE_BATCH = 32
BASE_MODEL = "617-b37c78a93962ecd3b4d64c17c1e4e9452e695497"
LICENSE_MUSCIMA = "CC BY-NC-SA 4.0 (CVC-MUSCIMA, MUSCIMA++)"
LICENSE_PUBLIC = "public domain sources"
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
GIT_ROOT = Path(__file__).resolve().parents[2]
VAL_SHARE = 0.1
SPLIT_SEED = 0
HOME_HELP = (
    "The reader goes to $HANDWRITTEN_HOME/readers/NAME and the run to $HANDWRITTEN_HOME/runs/NAME;"
    " HANDWRITTEN_HOME defaults to ~/handwritten and only this command reads it."
)


class TimeCapCallback(TrainerCallback):
    """
    Stops training once the time is up, saving first. With load_best_model_at_end the best
    epoch so far is what the trainer then keeps.
    """

    def __init__(self, hours: float) -> None:
        self.seconds = hours * 3600
        self.started = time.monotonic()

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self.started = time.monotonic()

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if time.monotonic() - self.started >= self.seconds:
            eprint("Time cap reached, stopping and keeping the best epoch")
            control.should_training_stop = True
            control.should_save = True


def handwritten_home() -> Path:
    return Path(os.environ.get("HANDWRITTEN_HOME", "~/handwritten")).expanduser()


def free_gpu_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, _total = torch.cuda.mem_get_info()
    return free / 1024**3


def reserve_gpu(reserve_gb: float) -> float:
    """
    Caps this process's share of the card so that reserve_gb of the memory free now stays free
    for the live app that shares the GPU: the fraction of the total that is free now less the
    reserve. Returns the cap in GB. Call it before the model is loaded.
    """
    free, total = torch.cuda.mem_get_info()
    cap = free - reserve_gb * 1024**3
    if cap <= 0:
        _refuse(f"Nothing left after reserving {reserve_gb} GB of {free / 1024**3:.1f} GB free")
    torch.cuda.set_per_process_memory_fraction(float(cap / total))  # must be a float
    return cap / 1024**3


def work_of(sample: str) -> str:
    """
    The work an index line comes from. build_set names its strips
    <work>-vrv-<number>-<part>-<draw>.png, so the work is the name before "-vrv-"; a name
    without it is its own work but for the trailing -<draw>.
    """
    stem = Path(sample.split(",", 1)[0]).stem
    if "-vrv-" in stem:
        return stem.split("-vrv-", 1)[0]
    return stem.rsplit("-", 1)[0]


def split_by_work(
    samples: list[str], val_share: float = VAL_SHARE, seed: int = SPLIT_SEED
) -> tuple[list[str], list[str]]:
    """
    (training, validation): whole works, shuffled with the seed, go to validation until it
    holds at least val_share of the samples, so a staff's draws never land on both sides.
    """
    groups: dict[str, list[str]] = {}
    for sample in samples:
        groups.setdefault(work_of(sample), []).append(sample)
    works = sorted(groups)
    random.Random(seed).shuffle(works)
    training: list[str] = []
    validation: list[str] = []
    wanted = val_share * len(samples)
    for work in works:
        side = validation if len(validation) < wanted else training
        side.extend(groups[work])
    random.Random(seed).shuffle(training)
    return training, validation


def build_training_args(
    output_dir: str, logging_dir: str, batch: int, epochs: int, flags: dict[str, bool]
) -> TrainingArguments:
    return TrainingArguments(
        output_dir,
        torch_compile=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=1e-5,
        optim="adamw_torch_fused",
        gradient_accumulation_steps=max(1, math.ceil(EFFECTIVE_BATCH / batch)),
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch * 2,
        num_train_epochs=epochs,
        weight_decay=0.05,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        save_total_limit=2,
        report_to=["tensorboard"],
        logging_dir=logging_dir,
        label_names=label_names,
        logging_nan_inf_filter=False,
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
        bf16=flags["bf16"],
        fp16=flags["fp16"],
    )


def homr_version(root: Path = GIT_ROOT) -> str:
    """The commit of the homr checkout, with -dirty when its tree has uncommitted changes."""
    try:
        return subprocess.run(
            ["git", "describe", "--always", "--dirty"],  # noqa: S603, S607
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_reader_json(
    folder: Path,
    name: str,
    index_path: Path,
    samples: int,
    hours: float,
    eval_accuracy: float,
    licence: str,
) -> None:
    data = {
        "name": name,
        "base": BASE_MODEL,
        "homr": homr_version(),
        "index": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "samples": samples,
        "hours": hours,
        "eval_accuracy": eval_accuracy,
        "license": licence,
        "date": date.today().isoformat(),
    }
    (folder / "reader.json").write_text(json.dumps(data, indent=2) + "\n")


def checkpoint_path() -> Path:
    """Checkpoint 617, as homr's Config finds it (relative to the working directory)."""
    return Path(Config().filepaths.checkpoint)


def licence_for(index_path: Path) -> str:
    """
    The licence follows from the set: symbols from the CVC-MUSCIMA / MUSCIMA++ bank make it
    share-alike, non-commercial. It trusts the summary.json next to the index, so an index
    filtered or edited by hand must stay in its set's folder (beside that set's summary.json).
    """
    summary_path = index_path.parent / "summary.json"
    if not summary_path.is_file():
        _refuse(f"No summary.json next to {index_path}, rebuild the set with build_set")
    summary = json.loads(summary_path.read_text())
    if "muscima" not in summary:
        _refuse(f"{summary_path} has no muscima field, rebuild the set with build_set")
    return LICENSE_MUSCIMA if summary["muscima"] else LICENSE_PUBLIC


def _refuse(message: str) -> None:
    eprint(message)
    sys.exit(2)


def _prepare_model() -> torch.nn.Module:
    """Checkpoint 617 with a trainable encoder; the decoder stays frozen but for the lifts."""
    model = load_model(Config())
    for param in model.encoder.parameters():
        param.requires_grad = True
    model.unfreeze_backbone()
    model.freeze_decoder()
    model.unfreeze_lift_decoder()
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m training.handwritten.train",
        description="Fine-tunes checkpoint 617 on a handwritten set and exports a named reader.",
        epilog=HOME_HELP,
    )
    parser.add_argument("--index", required=True, help="index.txt of absolute image,tokens lines")
    parser.add_argument("--name", required=True, help="reader name; see HANDWRITTEN_HOME below")
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument(
        "--gpu-reserve-gb",
        type=float,
        default=2.0,
        help="GPU memory (of what is free at the start) left to the live app",
    )
    args = parser.parse_args(argv)

    if not NAME_PATTERN.fullmatch(args.name):
        _refuse(f"Bad reader name {args.name}")
    home = handwritten_home()
    reader_dir = home / "readers" / args.name
    if reader_dir.exists():
        _refuse(f"Reader {args.name} exists")
    run_dir = home / "runs" / args.name
    if run_dir.exists():
        _refuse(f"Run {args.name} exists")  # its validation cache and checkpoints would be reused
    index_path = Path(args.index)
    if not index_path.is_file():
        _refuse(f"Index {args.index} not found")
    licence = licence_for(index_path)
    if not checkpoint_path().is_file():
        _refuse(f"Checkpoint {checkpoint_path()} not found, run from the homr checkout")
    free = free_gpu_gb()
    if free < MIN_FREE_GPU_GB:
        _refuse(f"Not enough free GPU memory: {free:.1f} GB, needs {MIN_FREE_GPU_GB} GB")

    reserve_gpu(args.gpu_reserve_gb)

    lines = [line for line in index_path.read_text().splitlines() if line.strip()]
    training, validation = split_by_work(_filter_valid_samples(lines))
    samples = len(training) + len(validation)
    eprint(f"Training with {len(training)} and validating with {len(validation)}")
    run_dir.mkdir(parents=True)

    config = Config()
    train_data = DataLoader(training, config, is_validation=False)
    validation_data = DataLoader(
        validation, config, is_validation=True, cache_dir=str(run_dir / "validation_cache")
    )
    model = _prepare_model()
    train_args = build_training_args(
        str(run_dir / "checkpoints"),
        str(run_dir / "logs"),
        args.batch,
        args.epochs,
        precision_flags(native_bf16()),
    )
    trainer = HomrTrainer(
        model,
        train_args,
        train_dataset=train_data,
        data_collator=collate_trimmed,
        eval_dataset=validation_data,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3),
            TimeCapCallback(args.hours),
        ],
        distribute=Distribute(),
    )
    started = time.monotonic()
    trainer.train()
    hours = (time.monotonic() - started) / 3600
    eval_accuracy = float(trainer.evaluate()["eval_accuracy"])

    best = run_dir / "model.pth"
    torch.save(model.state_dict(), best)
    export_reader(str(best), reader_dir)
    write_reader_json(
        reader_dir,
        args.name,
        index_path,
        samples,
        round(hours, 2),
        eval_accuracy,
        licence,
    )
    eprint(f"Reader {args.name} written to {reader_dir}")


if __name__ == "__main__":
    main()
