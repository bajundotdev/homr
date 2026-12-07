# ruff: noqa: S101
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
from transformers import TrainerControl, TrainerState

from homr.transformer.configs import Config
from training.handwritten import train

FIELDS = {
    "name",
    "base",
    "homr",
    "index",
    "samples",
    "hours",
    "eval_accuracy",
    "license",
    "date",
}


def _setup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, summary: dict[str, Any] | None = None
) -> Path:
    monkeypatch.setenv("HANDWRITTEN_HOME", str(tmp_path / "home"))
    data = tmp_path / "set"
    data.mkdir()
    (data / "index.txt").write_text("a.png,x\n")
    if summary is not None:
        (data / "summary.json").write_text(json.dumps(summary))
    return data / "index.txt"


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    free_gb: float = 12.0,
    summary: dict[str, Any] | None = None,
    checkpoint: bool = True,
) -> mock.MagicMock:
    index = _setup(monkeypatch, tmp_path, {"muscima": None} if summary is None else summary)
    checkpoint_file = tmp_path / "617.pth"
    if checkpoint:
        checkpoint_file.write_text("weights")
    loader = mock.MagicMock()
    with (
        mock.patch.object(train, "free_gpu_gb", return_value=free_gb),
        mock.patch.object(train, "checkpoint_path", return_value=checkpoint_file),
        mock.patch.object(train, "load_model", loader),
        pytest.raises(SystemExit) as raised,
    ):
        train.main(["--index", str(index), "--name", "mine"])
    assert raised.value.code == 2
    return loader


def test_refuses_without_enough_free_gpu_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    loader = _run_main(monkeypatch, tmp_path, 5.0)
    assert "Not enough free GPU memory: 5.0 GB, needs 6 GB" in capsys.readouterr().err
    loader.assert_not_called()
    assert not (tmp_path / "home" / "readers" / "mine").exists()
    assert not (tmp_path / "home" / "runs" / "mine").exists()


def test_refuses_an_existing_reader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    existing = tmp_path / "home" / "readers" / "mine"
    existing.mkdir(parents=True)
    (existing / "reader.json").write_text("old")
    loader = _run_main(monkeypatch, tmp_path)
    assert "Reader mine exists" in capsys.readouterr().err
    loader.assert_not_called()
    assert (existing / "reader.json").read_text() == "old"
    assert sorted(p.name for p in existing.iterdir()) == ["reader.json"]


def test_refuses_an_existing_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "home" / "runs" / "mine" / "validation_cache"
    cache.mkdir(parents=True)
    (cache / "0.png").write_text("stale")
    loader = _run_main(monkeypatch, tmp_path)
    assert "Run mine exists" in capsys.readouterr().err
    loader.assert_not_called()
    assert [p.name for p in cache.iterdir()] == ["0.png"]


def test_refuses_a_missing_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    loader = _run_main(monkeypatch, tmp_path, checkpoint=False)
    assert "617.pth not found" in capsys.readouterr().err
    loader.assert_not_called()


def test_refuses_a_set_without_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index = _setup(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as raised:
        train.main(["--index", str(index), "--name", "mine"])
    assert raised.value.code == 2
    assert "No summary.json" in capsys.readouterr().err


def test_refuses_a_summary_without_the_muscima_field(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_main(monkeypatch, tmp_path, summary={"samples": 3})
    assert "has no muscima field" in capsys.readouterr().err


def test_licence_follows_the_summary(tmp_path: Path) -> None:
    index = tmp_path / "index.txt"
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"muscima": "bank.json"}))
    assert train.licence_for(index) == train.LICENSE_MUSCIMA
    summary.write_text(json.dumps({"muscima": None}))
    assert train.licence_for(index) == train.LICENSE_PUBLIC


def test_time_cap_stops_and_keeps_the_best() -> None:
    callback = train.TimeCapCallback(hours=0)
    args = train.build_training_args(
        "out", "logs", batch=8, epochs=15, flags={"bf16": False, "fp16": False}
    )
    assert args.load_best_model_at_end
    state = TrainerState()
    control = TrainerControl()
    callback.on_train_begin(args, state, control)
    callback.on_step_end(args, state, control)
    assert control.should_training_stop
    assert control.should_save


def test_reader_json_is_complete(tmp_path: Path) -> None:
    index = tmp_path / "index.txt"
    index.write_text("a.png,x\nb.png,y\n")
    folder = tmp_path / "reader"
    folder.mkdir()
    train.write_reader_json(
        folder,
        name="mine",
        index_path=index,
        samples=2,
        hours=1.5,
        eval_accuracy=0.9,
        licence=train.LICENSE_MUSCIMA,
    )
    data: dict[str, Any] = json.loads((folder / "reader.json").read_text())
    assert set(data) == FIELDS
    assert data["name"] == "mine"
    assert data["base"].startswith("617-b37c78a")
    assert data["index"] == hashlib.sha256(index.read_bytes()).hexdigest()
    assert data["samples"] == 2
    assert data["license"] == "CC BY-NC-SA 4.0 (CVC-MUSCIMA, MUSCIMA++)"
    train.write_reader_json(
        folder,
        name="mine",
        index_path=index,
        samples=2,
        hours=1.5,
        eval_accuracy=0.9,
        licence=train.LICENSE_PUBLIC,
    )
    assert json.loads((folder / "reader.json").read_text())["license"] == "public domain sources"


# --- final review fix pass A ---------------------------------------------------------------


def _tiny_onnx(path: str) -> None:
    """A one-node float model (output = input * 2) with homr's input and output names."""
    import numpy as np  # noqa: PLC0415
    import onnx  # noqa: PLC0415
    from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415

    two = numpy_helper.from_array(np.full((1, 3), 2.0, np.float32), "two")
    graph = helper.make_graph(
        [helper.make_node("Mul", ["input", "two"], ["output"])],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])],
        [two],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


def test_export_writes_fp16_pairs_the_gpu_path_can_feed(tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415

    from training.handwritten import export  # noqa: PLC0415

    def fake_convert(_overwrite: bool, path_out: str) -> str:
        _tiny_onnx(path_out)
        return path_out

    checkpoint = tmp_path / "model.pth"
    checkpoint.write_text("weights")
    out = tmp_path / "reader"
    with (
        mock.patch.object(export, "split_weights"),
        mock.patch.object(export, "convert_encoder", side_effect=fake_convert),
        mock.patch.object(export, "convert_decoder", side_effect=fake_convert),
        mock.patch.object(export, "simplify_onnx_model"),
    ):
        export.export_reader(str(checkpoint), out)
    assert sorted(p.name for p in out.iterdir()) == [
        "decoder.onnx",
        "decoder_fp16.onnx",
        "encoder.onnx",
        "encoder_fp16.onnx",
    ]
    for name, dtype in (("encoder.onnx", np.float32), ("encoder_fp16.onnx", np.float16)):
        session = ort.InferenceSession(str(out / name), providers=["CPUExecutionProvider"])
        result = session.run(None, {"input": np.ones((1, 3), dtype)})[0]
        assert result.dtype == dtype
        assert result.tolist() == [[2.0, 2.0, 2.0]]


CHECKPOINT_617 = Path(Config().filepaths.checkpoint)


@pytest.mark.skipif(not CHECKPOINT_617.is_file(), reason="checkpoint 617 is not downloaded")
def test_exported_617_fp16_encoder_takes_float16(tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415

    from homr.staff_parsing import get_tr_omr_canvas_size  # noqa: PLC0415
    from training.handwritten.export import export_reader  # noqa: PLC0415

    encoder, _decoder, encoder_fp16, _decoder_fp16 = export_reader(
        str(CHECKPOINT_617), tmp_path / "reader"
    )
    config = Config()
    width, height = (int(v) for v in get_tr_omr_canvas_size((config.max_height, config.max_width)))
    session = ort.InferenceSession(str(encoder_fp16), providers=["CPUExecutionProvider"])
    image = np.zeros((1, config.channels, height, width), np.float16)
    assert session.run(None, {"input": image})[0].dtype == np.float16
    assert encoder.is_file()


def _index_of_works(tmp_path: Path, works: int, staves: int) -> list[str]:
    """index lines named as build_set names its strips: <work>-vrv-<number>-<part>-<draw>.png"""
    lines = []
    for work in range(works):
        for staff in range(staves):
            for draw in range(2):
                stem = tmp_path / f"bach-bwv{work:03d}-vrv-{staff}-0-{draw}"
                lines.append(f"{stem}.png,{stem}.tokens")
    return lines


def _work_of(line: str) -> str:
    return Path(line.split(",", maxsplit=1)[0]).name.split("-vrv-")[0]


def test_validation_split_keeps_each_work_on_one_side(tmp_path: Path) -> None:
    samples = _index_of_works(tmp_path, works=37, staves=3)
    training, validation = train.split_by_work(samples, val_share=0.1, seed=0)
    assert sorted(training + validation) == sorted(samples)
    assert not {_work_of(s) for s in training} & {_work_of(s) for s in validation}
    assert len(validation) >= 0.1 * len(samples)
    assert len(validation) < 0.1 * len(samples) + 6  # whole works, no more than one extra
    assert train.split_by_work(samples, val_share=0.1, seed=0) == (training, validation)


def test_main_trains_and_validates_on_different_works(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index = _setup(monkeypatch, tmp_path, {"muscima": None})
    index.write_text("\n".join(_index_of_works(tmp_path, works=20, staves=2)) + "\n")
    checkpoint_file = tmp_path / "617.pth"
    checkpoint_file.write_text("weights")
    loaders: dict[bool, list[str]] = {}

    def fake_loader(samples: list[str], _config: Any, is_validation: bool = False, **_: Any) -> Any:
        loaders[is_validation] = samples
        return samples

    class Stop(Exception):
        pass

    with (
        mock.patch.object(train, "free_gpu_gb", return_value=12.0),
        mock.patch.object(train, "reserve_gpu"),
        mock.patch.object(train, "checkpoint_path", return_value=checkpoint_file),
        mock.patch.object(train, "_filter_valid_samples", side_effect=list),
        mock.patch.object(train, "DataLoader", side_effect=fake_loader),
        mock.patch.object(train, "_prepare_model", side_effect=Stop),
        pytest.raises(Stop),
    ):
        train.main(["--index", str(index), "--name", "mine"])
    assert loaders[True] and loaders[False]
    assert not {_work_of(s) for s in loaders[True]} & {_work_of(s) for s in loaders[False]}


def _git(repo: Path, *args: str) -> None:
    import subprocess  # noqa: PLC0415

    command = ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args]
    subprocess.run(command, cwd=repo, check=True, capture_output=True)  # noqa: S603


def test_homr_version_marks_an_uncommitted_tree(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "code.py").write_text("a = 1\n")
    _git(repo, "add", "code.py")
    _git(repo, "commit", "-qm", "first")
    clean = train.homr_version(repo)
    assert clean and not clean.endswith("-dirty")
    (repo / "code.py").write_text("a = 2\n")
    assert train.homr_version(repo) == clean + "-dirty"
    assert train.homr_version(tmp_path / "not-a-repo") == "unknown"


def test_licence_names_both_muscima_sets() -> None:
    assert train.LICENSE_MUSCIMA == "CC BY-NC-SA 4.0 (CVC-MUSCIMA, MUSCIMA++)"
    assert train.LICENSE_PUBLIC == "public domain sources"
    assert "summary.json" in (train.licence_for.__doc__ or "")


def test_reserve_gpu_leaves_the_reserve_free() -> None:
    gb = 1024**3
    with (
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(7 * gb, 8 * gb)),
        mock.patch.object(torch.cuda, "set_per_process_memory_fraction") as set_fraction,
    ):
        cap = train.reserve_gpu(2.0)
    set_fraction.assert_called_once_with(5 / 8)
    assert cap == pytest.approx(5.0)


def test_reserve_gpu_happens_before_the_model_loads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index = _setup(monkeypatch, tmp_path, {"muscima": None})
    checkpoint_file = tmp_path / "617.pth"
    checkpoint_file.write_text("weights")
    calls = mock.MagicMock()

    class Stop(Exception):
        pass

    calls.load_model.side_effect = Stop
    with (
        mock.patch.object(train, "free_gpu_gb", return_value=12.0),
        mock.patch.object(train, "checkpoint_path", return_value=checkpoint_file),
        mock.patch.object(train, "reserve_gpu", calls.reserve_gpu),
        mock.patch.object(train, "load_model", calls.load_model),
        mock.patch.object(train, "_filter_valid_samples", side_effect=list),
        mock.patch.object(train, "DataLoader"),
        pytest.raises(Stop),
    ):
        train.main(["--index", str(index), "--name", "mine", "--gpu-reserve-gb", "3"])
    assert [c[0] for c in calls.mock_calls[:2]] == ["reserve_gpu", "load_model"]
    calls.reserve_gpu.assert_called_once_with(3.0)


def test_help_documents_handwritten_home(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        train.main(["--help"])
    assert "HANDWRITTEN_HOME" in capsys.readouterr().out
    assert "HANDWRITTEN_HOME" in (train.__doc__ or "")
    assert "only" in (train.__doc__ or "")  # says no other tool reads it


# --- probe ---------------------------------------------------------------------------------


def test_probe_seq_len_from_an_index(tmp_path: Path) -> None:
    from training.handwritten import probe  # noqa: PLC0415

    lines = []
    for k in range(100):
        tokens = tmp_path / f"{k}.tokens"
        tokens.write_text("x\n")
        lines.append(f"{tmp_path / f'{k}.png'},{tokens}")
    index = tmp_path / "index.txt"
    index.write_text("\n".join(lines) + "\n")
    lengths = {str(tmp_path / f"{k}.tokens"): 10 + k for k in range(100)}  # 10 .. 109
    with mock.patch.object(probe, "read_tokens", side_effect=lambda p: [0] * lengths[p]):
        # 99th percentile (the value at or above it) 109 tokens, + BOS and EOS = 111, up to 128
        assert probe.seq_len_of_index(index) == 128


def test_probe_recommendation_keeps_a_gigabyte_of_headroom() -> None:
    from training.handwritten import probe  # noqa: PLC0415

    fits = probe.recommend(peak_gb=4.0, free_gb=8.0, reserve_gb=2.0)
    assert fits["fits"] is True
    assert "peak + 1 GB <= free - reserve" in str(fits["rule"])
    tight = probe.recommend(peak_gb=5.5, free_gb=8.0, reserve_gb=2.0)
    assert tight["fits"] is False


def test_probe_cli_takes_seq_len_from_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from training.handwritten import probe  # noqa: PLC0415

    index = tmp_path / "index.txt"
    index.write_text("a.png,a.tokens\n")
    result = {"peak_gb": 1.0}
    with (
        mock.patch.object(probe, "seq_len_of_index", return_value=192) as seq_len,
        mock.patch.object(probe, "probe", return_value=result) as run,
    ):
        probe.main(["--batch", "4", "--index", str(index), "--gpu-reserve-gb", "2"])
    seq_len.assert_called_once_with(index)
    run.assert_called_once_with(4, 50, 192, 2.0)
    assert json.loads(capsys.readouterr().out) == result
