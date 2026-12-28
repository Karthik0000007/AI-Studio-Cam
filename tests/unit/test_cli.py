from pathlib import Path

import pytest

from ai_studio_cam.adapters import camera
from ai_studio_cam.adapters.model_store import ModelStore
from ai_studio_cam.cli import main
from ai_studio_cam.domain.errors import CameraUnavailable
from ai_studio_cam.domain.types import SourceInfo


@pytest.fixture(autouse=True)
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AISC_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data"


def test_models_list_shows_what_is_missing(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "list"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert [line.split() for line in lines] == [
        ["yolox_s", "missing", "Apache-2.0"],
        ["yolox_tiny", "missing", "Apache-2.0"],
        ["yunet", "missing", "MIT"],
        ["siglip2_vision", "missing", "Apache-2.0"],
        ["siglip2_text", "missing", "Apache-2.0"],
        ["siglip2_tokenizer", "missing", "Apache-2.0"],
        ["whisper_encoder", "missing", "MIT"],
        ["whisper_decoder", "missing", "MIT"],
        ["whisper_tokens", "missing", "MIT"],
        ["reazon_encoder", "missing", "Apache-2.0"],
        ["reazon_decoder", "missing", "Apache-2.0"],
        ["reazon_joiner", "missing", "Apache-2.0"],
        ["reazon_tokens", "missing", "Apache-2.0"],
    ]


@pytest.mark.parametrize(("arguments", "speech"), [([], False), (["--voice"], True)])
def test_speech_models_are_only_fetched_on_request(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    speech: bool,
) -> None:
    fetched = []

    def fetch(self: ModelStore, model_id: str) -> Path:
        fetched.append(model_id)
        return Path(model_id)

    monkeypatch.setattr(ModelStore, "fetch", fetch)

    assert main(["models", "fetch", *arguments]) == 0

    assert "yolox_s" in fetched
    assert ("whisper_encoder" in fetched) is speech
    assert ("reazon_encoder" in fetched) is speech


def test_fetching_an_unknown_model_fails_before_any_download(
    capsys: pytest.CaptureFixture[str], data_dir: Path
) -> None:
    assert main(["models", "fetch", "yolox_s", "nonsense"]) == 1

    assert "not_found" in capsys.readouterr().err
    assert not data_dir.exists()


def test_invalid_setting_is_a_readable_error(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AISC_PORT", "many")

    assert main(["models", "list"]) == 1
    assert "AISC_PORT" in capsys.readouterr().err


def test_doctor_reports_each_component_with_a_fix(
    capsys: pytest.CaptureFixture[str], data_dir: Path
) -> None:
    assert main(["doctor"]) == 1

    output = capsys.readouterr().out
    lines = {line.split()[0]: line for line in output.splitlines() if line[:1].isalpha()}
    assert "ready" in lines["storage"]
    assert "failed" in lines["yolox_s"]
    assert "model_missing" in lines["yolox_s"]
    assert "aisc models fetch yolox_s" in output
    assert "failed" in lines["yunet"]
    assert "failed" in lines["siglip2_text"]
    assert "disabled" in lines["voice"]
    assert "yolox_tiny" not in lines
    assert [path for path in data_dir.rglob("*") if path.is_file()] == []


def test_doctor_reports_an_unusable_data_folder(
    capsys: pytest.CaptureFixture[str], data_dir: Path
) -> None:
    data_dir.write_text("a file where the folder should be", encoding="utf-8")

    assert main(["doctor"]) == 1

    output = capsys.readouterr().out
    assert "storage_unavailable" in output
    assert "AISC_DATA_DIR" in output


def test_cameras_lists_what_was_found(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(camera, "list_cameras", lambda: [SourceInfo("camera:1", 640, 480, 30.0)])
    assert main(["cameras"]) == 0
    assert "camera:1" in (output := capsys.readouterr().out)
    assert "640x480" in output

    monkeypatch.setattr(camera, "list_cameras", lambda: [])
    assert main(["cameras"]) == 1
    assert "No camera" in capsys.readouterr().out


@pytest.mark.parametrize(("arguments", "opened"), [([], False), (["--camera"], True)])
def test_doctor_opens_the_camera_only_when_asked(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    opened: bool,
) -> None:
    calls = []

    def open_camera(self: camera.CameraSource) -> None:
        calls.append(self)
        raise CameraUnavailable("busy")

    monkeypatch.setattr(camera.CameraSource, "open", open_camera)

    main(["doctor", *arguments])

    output = capsys.readouterr().out
    assert bool(calls) is opened
    assert ("camera_unavailable" in output) is opened
    assert "camera " in output
