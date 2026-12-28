import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeDetector

from ai_studio_cam import wiring
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.api.app import Server, open_socket
from ai_studio_cam.cli import main
from ai_studio_cam.config import Paths
from ai_studio_cam.domain.types import EventReason


@pytest.fixture(autouse=True)
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AISC_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data"


def test_serve_announces_its_address_and_stops(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    monkeypatch.setattr(Server, "run", lambda self, sockets=None: self.on_started())
    with open_socket(0) as listener:
        port = listener.getsockname()[1]

    assert main(["serve", "--port", str(port)]) == 0

    assert opened == [f"http://127.0.0.1:{port}"]
    assert f"http://127.0.0.1:{port}" in capsys.readouterr().out


def test_serve_can_leave_the_browser_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    monkeypatch.setattr(Server, "run", lambda self, sockets=None: self.on_started())
    with open_socket(0) as listener:
        port = listener.getsockname()[1]

    assert main(["serve", "--no-browser", "--port", str(port)]) == 0

    assert opened == []


def test_serve_reports_a_port_in_use(capsys: pytest.CaptureFixture[str]) -> None:
    with open_socket(0) as listener:
        assert main(["serve", "--port", str(listener.getsockname()[1])]) == 1

    assert "port_in_use" in capsys.readouterr().err


def test_run_keeps_memories_as_long_as_the_saved_preference_says(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_clip: Callable[[np.ndarray, int], Path],
) -> None:
    paths = Paths.from_data_dir(data_dir)
    repo = EventRepository(paths.db, SnapshotStore(paths.snapshots))
    repo.open()
    repo.save_settings({"retention_days": 30, "memory_enabled": True})
    repo.add(
        np.zeros((4, 4, 3), np.uint8),
        captured_at=datetime.now(UTC) - timedelta(days=20),
        reason=EventReason.MANUAL,
        faces_masked=0,
        detector_id="fake",
        detections=[],
    )
    repo.close()
    clip = make_clip(np.zeros((48, 64, 3), np.uint8), 3)
    monkeypatch.setattr(wiring, "make_detector", lambda settings, models: FakeDetector())

    assert main(["run", "--memory", "--source", f"file:{clip}"]) == 0

    repo.open()
    try:
        assert repo.count() >= 1
        assert repo.recent(100)[-1].captured_at < datetime.now(UTC) - timedelta(days=19)
    finally:
        repo.close()
    assert not [thread for thread in threading.enumerate() if thread.name == "memory"]
