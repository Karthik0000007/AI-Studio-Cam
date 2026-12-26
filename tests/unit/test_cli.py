from pathlib import Path

import pytest

from ai_studio_cam.cli import main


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
    ]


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
