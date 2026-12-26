import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from fakes import FakeDetector

from ai_studio_cam.adapters import yolox
from ai_studio_cam.cli import main
from ai_studio_cam.config import load_settings
from ai_studio_cam.domain.errors import ModelMissing

type MakeClip = Callable[[np.ndarray, int], Path]
GREY = np.full((48, 64, 3), 90, np.uint8)


@pytest.fixture
def detector(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeDetector:
    monkeypatch.setenv("AISC_DATA_DIR", str(tmp_path / "data"))
    fake = FakeDetector()
    monkeypatch.setattr(yolox, "YoloxDetector", lambda *args, **options: fake)
    return fake


def test_run_prints_one_json_line_per_result(
    detector: FakeDetector, make_clip: MakeClip, capsys: pytest.CaptureFixture[str]
) -> None:
    clip = make_clip(GREY, 4)

    assert main(["run", "--source", f"file:{clip}", "--no-memory"]) == 0

    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert results
    assert results[-1]["frame_id"] == 4
    assert results[-1]["captured_at"].endswith("+00:00")
    assert results[-1]["detections"] == [
        {"class": "cup", "confidence": 0.9, "box": [1.0, 1.0, 5.0, 5.0]}
    ]


def test_run_fails_when_the_detector_cannot_start(
    detector: FakeDetector, make_clip: MakeClip, capsys: pytest.CaptureFixture[str]
) -> None:
    detector.load_error = ModelMissing("run: aisc models fetch yolox_s")

    assert main(["run", "--source", f"file:{make_clip(GREY, 2)}", "--no-memory"]) == 1

    error = capsys.readouterr().err
    assert "model_missing" in error
    assert "aisc models fetch yolox_s" in error


def test_run_reports_a_missing_video_instead_of_retrying(
    detector: FakeDetector, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", "--source", f"file:{tmp_path / 'none.mp4'}", "--no-memory"]) == 1
    assert "camera_unavailable" in capsys.readouterr().err


@pytest.mark.model
def test_run_finds_the_cup_in_a_real_video(
    make_clip: MakeClip,
    fixtures: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AISC_DATA_DIR", str(load_settings().data_dir))
    clip = make_clip(cv2.imread(str(fixtures / "coffee.png")), 5)

    assert main(["run", "--source", f"file:{clip}", "--no-memory"]) == 0

    last = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert "cup" in {found["class"] for found in last["detections"]}
