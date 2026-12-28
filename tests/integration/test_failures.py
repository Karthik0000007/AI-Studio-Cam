"""One test for each row of the failure table in the plan, through the HTTP interface.

The camera is simulated everywhere. The part that fails is the real one.
"""

import contextlib
import errno
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeSource, wait_until
from fastapi.testclient import TestClient
from studio_kit import Kit

from ai_studio_cam.adapters import sqlite_repo
from ai_studio_cam.adapters.camera import CameraSource
from ai_studio_cam.adapters.model_store import ModelStore, load_manifest
from ai_studio_cam.adapters.siglip2 import Siglip2Encoder
from ai_studio_cam.adapters.yolox import INPUT_SIZES, YoloxDetector
from ai_studio_cam.domain.errors import CameraDisconnected
from ai_studio_cam.voice.asr import Voice


class BusyCapture:
    """What OpenCV returns on Windows while another app uses the camera: open, but no image."""

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, Any]:
        return False, None

    def set(self, prop: int, value: float) -> bool:
        return True

    def get(self, prop: int) -> float:
        return 0.0

    def release(self) -> None:
        pass


def component(client: TestClient, name: str) -> tuple[str, str | None]:
    parts = client.get("/api/v1/status").json()["components"]
    return next((part["state"], part["code"]) for part in parts if part["name"] == name)


def save_one(folder: Path) -> None:
    """Leave one memory of a cup from an earlier run."""
    with Kit(folder).client() as client:
        start(client)
        assert client.post("/api/v1/snapshots").status_code == 201


def start(client: TestClient) -> None:
    client.post("/api/v1/session/start")
    wait_until(lambda: client.get("/readyz").status_code == 200)


def search(client: TestClient, text: str) -> tuple[str, int]:
    response = client.post("/api/v1/search", json={"text": text})
    assert response.status_code == 200, response.text
    return response.json()["answer"]["code"], len(response.json()["results"])


def test_camera_busy_at_startup(tmp_path: Path) -> None:
    save_one(tmp_path)
    busy = CameraSource(0, 640, 480, backends=[0], open_capture=lambda index, api: BusyCapture())

    with Kit(tmp_path, source=busy).client() as client:
        client.post("/api/v1/session/start")
        wait_until(lambda: component(client, "camera")[0] == "degraded")

        assert component(client, "camera") == ("degraded", "camera_unavailable")
        assert client.get("/").status_code == 200
        code, results = search(client, "Where is my cup?")
        assert (code, results > 0) == ("last_seen", True)


def test_camera_lost_while_running(tmp_path: Path) -> None:
    source = FakeSource({5: CameraDisconnected("unplugged")}, interval_s=0.005)
    source_kit = Kit(tmp_path, source=source)

    with source_kit.client() as client:
        client.post("/api/v1/session/start")
        wait_until(lambda: component(client, "camera")[0] == "degraded")

        assert component(client, "camera") == ("degraded", "camera_disconnected")
        assert client.post("/api/v1/snapshots").json()["code"] == "camera_unavailable"
        wait_until(lambda: component(client, "camera")[0] == "ready")
        wait_until(lambda: source_kit.studio.view() is not None)
        assert client.post("/api/v1/snapshots").status_code == 201


def test_detector_file_corrupt(tmp_path: Path) -> None:
    save_one(tmp_path)
    models = ModelStore(tmp_path / "models", load_manifest())
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "yolox_s.onnx").write_bytes(b"half of a download")
    detector = YoloxDetector(
        lambda: models.path("yolox_s"), INPUT_SIZES["yolox_s"], 0.35, 0.45, "cpu"
    )

    with Kit(tmp_path, detector=detector).client() as client:
        client.post("/api/v1/session/start")
        wait_until(lambda: component(client, "detector")[0] == "failed")

        assert component(client, "detector") == ("failed", "model_corrupt")
        memories = client.get("/api/v1/memories").json()["items"]
        assert memories
        assert client.get(memories[0]["image_url"]).status_code == 200


def test_encoder_missing(tmp_path: Path) -> None:
    save_one(tmp_path)
    models = ModelStore(tmp_path / "models", load_manifest())
    encoder = Siglip2Encoder(
        lambda: models.path("siglip2_vision"),
        lambda: models.path("siglip2_text"),
        lambda: models.path("siglip2_tokenizer"),
    )

    with Kit(tmp_path, encoder=encoder).client() as client:
        wait_until(lambda: component(client, "encoder")[0] == "failed")

        assert component(client, "encoder") == ("failed", "model_missing")
        by_object, objects = search(client, "Where is my cup?")
        assert (by_object, objects > 0) == ("last_seen", True)
        by_time, times = search(client, "What happened today?")
        assert (by_time, times > 0) == ("recap", True)
        assert search(client, "a sunny beach")[0] == "visual_unavailable"


def test_disk_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(descriptor: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    kit = Kit(tmp_path)
    with kit.client() as client:
        start(client)
        assert client.post("/api/v1/snapshots").status_code == 201
        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", full)
            refused = client.post("/api/v1/snapshots")

            assert (refused.status_code, refused.json()["code"]) == (507, "storage_full")
            assert component(client, "memory") == ("degraded", "storage_full")
            assert client.get("/api/v1/status").json()["saving"] is False
            view = kit.studio.view()
            assert view is not None
            wait_until(lambda: (new := kit.studio.view()) is not None and new is not view)
            files = [path for path in (tmp_path / "snapshots").rglob("*") if path.is_file()]
            assert len(files) == kit.repo.count()

        assert client.post("/api/v1/snapshots").status_code == 201
        assert component(client, "memory") == ("ready", None)


def test_database_locked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite_repo, "BUSY_TIMEOUT_S", 0.2)
    save_one(tmp_path)
    with contextlib.closing(sqlite3.connect(tmp_path / "memory.db", isolation_level=None)) as other:
        kit = Kit(tmp_path)
        with kit.client() as client:
            start(client)
            other.execute("BEGIN IMMEDIATE")

            refused = client.post("/api/v1/snapshots")

            assert (refused.status_code, refused.json()["code"]) == (503, "storage_unavailable")
            assert component(client, "memory") == ("degraded", "storage_unavailable")
            assert client.get("/api/v1/memories").json()["items"]
            other.execute("ROLLBACK")
            assert client.post("/api/v1/snapshots").status_code == 201
            assert component(client, "memory") == ("ready", None)


@pytest.mark.parametrize("intact_bytes", [0, 4096], ids=["whole file", "all but the first page"])
def test_database_damaged(tmp_path: Path, intact_bytes: int) -> None:
    save_one(tmp_path)
    database = tmp_path / "memory.db"
    healthy = database.read_bytes()
    damaged = healthy[:intact_bytes] + b"\xa5" * (len(healthy) - intact_bytes)
    database.write_bytes(damaged)
    pictures = sorted((tmp_path / "snapshots").rglob("*.jpg"))
    assert pictures

    kit = Kit(tmp_path)
    with kit.client() as client:
        assert component(client, "memory") == ("failed", "storage_damaged")
        for request in (
            client.get("/api/v1/memories"),
            client.post("/api/v1/search", json={"text": "Where is my cup?"}),
            client.delete(f"/api/v1/memories/{pictures[0].stem}"),
        ):
            assert (request.status_code, request.json()["code"]) == (503, "storage_damaged")
        assert client.get("/api/v1/settings").json()["storage"] is None
        client.post("/api/v1/session/start")
        wait_until(lambda: kit.studio.view() is not None)

    assert database.read_bytes() == damaged
    assert sorted((tmp_path / "snapshots").rglob("*.jpg")) == pictures


SAVER = """
import sys
from pathlib import Path
from studio_kit import Kit

kit = Kit(Path(sys.argv[1]))
kit.studio.start()
kit.run_camera()
kit.studio.snapshot()
print("saving", flush=True)
while True:
    kit.studio.snapshot()
"""


def test_killed_while_saving(tmp_path: Path) -> None:
    paths = os.pathsep.join(path for path in sys.path if path)
    for delay_s in (0.0, 0.05, 0.13):
        process = subprocess.Popen(
            [sys.executable, "-c", SAVER, str(tmp_path)],
            stdout=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": paths},
        )
        assert process.stdout is not None
        assert process.stdout.readline().strip() == b"saving"
        time.sleep(delay_s)
        process.kill()
        process.wait()
        process.stdout.close()

    kit = Kit(tmp_path)
    with kit.client() as client:
        assert component(client, "memory") == ("ready", None)
        page = client.get("/api/v1/memories?limit=100").json()
        assert len(page["items"]) >= 3
        assert all(client.get(item["image_url"]).status_code == 200 for item in page["items"])
        files = [path for path in (tmp_path / "snapshots").rglob("*") if path.is_file()]
        assert len(files) == kit.repo.count()


def test_voice_not_installed(tmp_path: Path) -> None:
    """Voice is optional, so its absence must change nothing else (A2)."""
    save_one(tmp_path)
    voice = Voice(Path, is_installed=lambda: False)

    with Kit(tmp_path, voice=voice).client() as client:
        start(client)

        assert component(client, "voice") == ("disabled", "voice_not_installed")
        assert client.get("/readyz").status_code == 200
        assert client.post("/api/v1/snapshots").status_code == 201
        assert search(client, "Where is my cup?")[0] == "last_seen"
