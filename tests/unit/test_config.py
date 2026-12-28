import logging
import os
import subprocess
import sys
from pathlib import Path

import platformdirs
import pytest

from ai_studio_cam.config import Paths, Settings, load_settings
from ai_studio_cam.domain.errors import InvalidSetting


@pytest.fixture(autouse=True)
def no_aisc_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.upper().startswith("AISC_"):
            monkeypatch.delenv(name)


def test_defaults_match_the_plan() -> None:
    settings = load_settings()

    assert settings.model_dump() == {
        "data_dir": Path(platformdirs.user_data_dir("ai-studio-cam")),
        "source": "camera:0",
        "width": 1280,
        "height": 720,
        "detector": "yolox_s",
        "confidence": 0.35,
        "nms_iou": 0.45,
        "provider": "auto",
        "memory_enabled": False,
        "face_masking": True,
        "cooldown_s": 5,
        "retention_days": 7,
        "max_storage_mb": 2048,
        "timezone": None,
        "locale": "en",
        "port": 8765,
    }


def test_paths_do_not_depend_on_the_working_directory(tmp_path: Path) -> None:
    code = (
        "from ai_studio_cam.config import Paths, load_settings; "
        "print(Paths.from_data_dir(load_settings().data_dir))"
    )
    outputs = []
    for name in ("one", "two"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / ".env").write_text(f"AISC_DATA_DIR={folder}", encoding="utf-8")
        outputs.append(subprocess.check_output([sys.executable, "-c", code], cwd=folder))

    assert outputs[0] == outputs[1]


def test_paths_are_inside_the_data_folder(tmp_path: Path) -> None:
    paths = Paths.from_data_dir(tmp_path)

    assert paths == Paths(
        data_dir=tmp_path,
        db=tmp_path / "memory.db",
        snapshots=tmp_path / "snapshots",
        models=tmp_path / "models",
        logs=tmp_path / "logs",
    )


def test_environment_overrides_a_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AISC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AISC_MEMORY_ENABLED", "true")

    settings = load_settings()

    assert settings.data_dir == tmp_path
    assert settings.memory_enabled is True


def test_unknown_variable_is_reported_without_its_value(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("AISC_SNAPSHOT_INTERVAL", "private-value")

    with caplog.at_level(logging.WARNING):
        load_settings()

    assert "AISC_SNAPSHOT_INTERVAL" in caplog.text
    assert "private-value" not in caplog.text


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AISC_CONFIDENCE", "1.5"),
        ("AISC_NMS_IOU", "0"),
        ("AISC_WIDTH", "0"),
        ("AISC_SOURCE", "webcam"),
        ("AISC_SOURCE", "camera:front"),
        ("AISC_SOURCE", "file:"),
        ("AISC_DETECTOR", "yolov8n"),
        ("AISC_PROVIDER", "tpu"),
        ("AISC_DATA_DIR", "relative/folder"),
        ("AISC_TIMEZONE", "Asia/Nowhere"),
        ("AISC_TIMEZONE", "../secrets"),
        ("AISC_RETENTION_DAYS", "0"),
        ("AISC_LOCALE", "fr"),
        ("AISC_PORT", "70000"),
        ("AISC_COOLDOWN_S", "-1"),
    ],
)
def test_invalid_value_names_the_setting(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(InvalidSetting, match=name) as error:
        load_settings()

    assert error.value.code == "invalid_setting"


def test_valid_choices_are_accepted() -> None:
    settings = Settings(source="file:C:/clips/desk.mp4", timezone="Asia/Tokyo", locale="ja")

    assert settings.source == "file:C:/clips/desk.mp4"
    assert settings.timezone == "Asia/Tokyo"
