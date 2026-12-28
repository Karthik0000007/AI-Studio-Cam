import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ai_studio_cam.adapters.onnx_session import open_session
from ai_studio_cam.adapters.siglip2 import Siglip2Encoder
from ai_studio_cam.adapters.yolox import CPU, CUDA, YoloxDetector
from ai_studio_cam.domain.errors import ProviderUnavailable


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Collect the options of every session instead of loading a model."""
    options: list[Any] = []

    class Session:
        def __init__(self, path: str, sess_options: Any = None, providers: Any = None) -> None:
            options.append(sess_options)

        def get_providers(self) -> list[str]:
            return [CPU]

        def get_inputs(self) -> list[Any]:
            return [type("Input", (), {"name": "images"})]

    monkeypatch.setattr("onnxruntime.InferenceSession", Session)
    monkeypatch.setattr("sentencepiece.SentencePieceProcessor", lambda model_proto: None)
    return options


def test_waiting_models_leave_the_processor_to_the_others(
    opened: list[Any], tmp_path: Path
) -> None:
    """Threads that wait in a loop made detection five times slower while a memory was encoded."""
    model = tmp_path / "model.onnx"
    model.write_bytes(b"")

    YoloxDetector(model, 640, 0.35, 0.45, "cpu").load()
    Siglip2Encoder(model, model, model).load()

    assert len(opened) == 3
    for options in opened:
        assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
        assert options.get_session_config_entry("session.inter_op.allow_spinning") == "0"


@pytest.fixture
def broken_cuda(opened: list[Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """ONNX Runtime offers CUDA, but its libraries are missing, so the session uses the CPU."""
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: [CUDA, CPU])
    monkeypatch.setattr("onnxruntime.preload_dlls", lambda: None)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"")
    return model


def test_a_graphics_card_that_does_not_work_is_reported(broken_cuda: Path) -> None:
    with pytest.raises(ProviderUnavailable):
        YoloxDetector(broken_cuda, 640, 0.35, 0.45, "cuda").load()


def test_the_processor_is_used_if_the_choice_is_automatic(broken_cuda: Path) -> None:
    YoloxDetector(broken_cuda, 640, 0.35, 0.45, "auto").load()


def test_nvidia_libraries_are_loaded_only_for_the_graphics_card(
    broken_cuda: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[bool] = []
    monkeypatch.setattr("onnxruntime.preload_dlls", lambda: loaded.append(True))

    YoloxDetector(broken_cuda, 640, 0.35, 0.45, "cpu").load()
    assert loaded == []
    YoloxDetector(broken_cuda, 640, 0.35, 0.45, "auto").load()
    assert loaded == [True]


def test_onnx_runtime_must_not_report_to_microsoft() -> None:
    """Its official builds send usage events unless this is set before they are loaded."""
    env = {name: value for name, value in os.environ.items() if name != "ORT_DISABLE_TELEMETRY"}
    code = "import ai_studio_cam, os; print(os.environ.get('ORT_DISABLE_TELEMETRY'))"

    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)

    assert result.stdout.strip() == "1", result.stderr


def test_telemetry_events_are_disabled_before_a_model_is_opened(
    opened: list[Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sessions_opened_before: list[int] = []
    monkeypatch.setattr(
        "onnxruntime.disable_telemetry_events", lambda: sessions_opened_before.append(len(opened))
    )

    open_session(tmp_path / "model.onnx", [CPU])

    assert sessions_opened_before == [0]
