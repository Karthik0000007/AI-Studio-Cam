import json
import shutil
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from fakes import FakeDetector, FakeMasker

from ai_studio_cam.adapters import yolox, yunet
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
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


def open_memories(data_dir: Path) -> tuple[EventRepository, SnapshotStore]:
    store = SnapshotStore(data_dir / "snapshots")
    repo = EventRepository(data_dir / "memory.db", store)
    repo.open()
    return repo, store


def test_run_saves_nothing_by_default(
    detector: FakeDetector, make_clip: MakeClip, tmp_path: Path
) -> None:
    assert main(["run", "--source", f"file:{make_clip(GREY, 4)}"]) == 0

    assert not (tmp_path / "data" / "memory.db").exists()
    assert not (tmp_path / "data" / "snapshots").exists()


def test_run_with_memory_saves_a_masked_event(
    detector: FakeDetector, make_clip: MakeClip, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(yunet, "YunetMasker", lambda *args: FakeMasker())

    assert main(["run", "--source", f"file:{make_clip(GREY, 6)}", "--memory"]) == 0

    repo, _ = open_memories(tmp_path / "data")
    (event,) = repo.recent(10)
    sighting = repo.last_sighting("cup")
    repo.close()
    assert event.faces_masked == 1
    assert sighting is not None
    assert sighting.last_event_id == event.id


def test_no_memory_option_wins_over_the_setting(
    detector: FakeDetector, make_clip: MakeClip, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AISC_MEMORY_ENABLED", "true")

    assert main(["run", "--source", f"file:{make_clip(GREY, 4)}", "--no-memory"]) == 0

    assert not (tmp_path / "data" / "memory.db").exists()


def test_run_stops_when_memories_cannot_be_saved(
    detector: FakeDetector, make_clip: MakeClip, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "memory.db").write_bytes(b"not a database" * 100)

    assert main(["run", "--source", f"file:{make_clip(GREY, 4)}", "--memory"]) == 1

    assert "storage_damaged" in capsys.readouterr().err
    assert detector.calls == 0


@pytest.mark.model
def test_real_person_is_saved_without_a_recognisable_face(
    make_clip: MakeClip, fixtures: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = load_settings().data_dir / "models"
    data_dir = tmp_path / "data"
    (data_dir / "models").mkdir(parents=True)
    for name in ("yolox_s.onnx", "yunet.onnx"):
        shutil.copy(models / name, data_dir / "models")
    monkeypatch.setenv("AISC_DATA_DIR", str(data_dir))
    clip = make_clip(cv2.imread(str(fixtures / "astronaut.png")), 20)

    assert main(["run", "--source", f"file:{clip}", "--memory"]) == 0

    repo, store = open_memories(data_dir)
    (event,) = repo.recent(10)
    data = np.frombuffer(store.open(event.image_path), np.uint8)
    repo.close()
    masker = yunet.YunetMasker(models / "yunet.onnx")
    masker.load()
    assert "person" in {found.class_name for found in event.detections}
    assert event.faces_masked == 1
    assert masker.mask(cv2.imdecode(data, cv2.IMREAD_COLOR))[1] == 0
