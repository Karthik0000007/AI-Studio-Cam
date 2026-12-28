import asyncio
import io
import json
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from fakes import detection, wait_until
from fastapi.testclient import TestClient
from studio_kit import LIVE, Kit

from ai_studio_cam.api.routes import _video
from ai_studio_cam.domain.types import EventReason

NOW = datetime.now(UTC)


@pytest.fixture
def kit(tmp_path: Path) -> Kit:
    return Kit(tmp_path)


@pytest.fixture
def client(kit: Kit) -> Iterator[TestClient]:
    with kit.client() as client:
        yield client


def save(kit: Kit, *classes: str, ago: timedelta = timedelta()) -> str:
    return kit.repo.add(
        np.full((48, 64, 3), 200, np.uint8),
        captured_at=NOW - ago,
        reason=EventReason.MANUAL,
        faces_masked=0,
        detector_id="fake",
        detections=[detection(name) for name in classes],
    ).id


def minutes(number: float) -> timedelta:
    return timedelta(minutes=number)


# --- Session and live data ---------------------------------------------------------------


def test_the_video_is_a_series_of_pictures_with_their_time(kit: Kit) -> None:
    """The test client cannot read an endless answer, so this reads the generator itself."""

    async def read(parts: int) -> bytes:
        video = _video(kit.studio)
        data = b"".join([await anext(video) for _ in range(1 + 2 * parts)])
        await video.aclose()
        return data

    kit.studio.start()
    kit.run_camera()
    try:
        first, second = asyncio.run(asyncio.wait_for(read(2), 5)).split(b"--frame\r\n")[1:3]
    finally:
        kit.studio.stop()

    times = []
    for part in (first, second):
        head, _, body = part.partition(b"\r\n\r\n")
        headers = dict(line.split(": ") for line in head.decode().split("\r\n"))
        picture = cv2.imdecode(np.frombuffer(body[:-2], np.uint8), cv2.IMREAD_COLOR)
        assert picture.shape == (48, 64, 3)
        assert int(headers["Content-Length"]) == len(body) - 2
        times.append(float(headers["X-Timestamp"]))
    assert NOW.timestamp() <= times[0] < times[1]


def test_session_is_controlled_and_reported(client: TestClient) -> None:
    status = client.get("/api/v1/status").json()
    assert (status["session"], status["saving"]) == ("stopped", False)
    assert [part["name"] for part in status["components"]] == [
        "camera",
        "detector",
        "memory",
        "encoder",
        "voice",
    ]

    assert client.post("/api/v1/session/start").json()["session"] == "running"
    wait_until(lambda: client.get("/api/v1/status").json()["saving"])
    assert client.post("/api/v1/session/pause").json()["session"] == "paused"
    assert client.post("/api/v1/session/stop").json()["session"] == "stopped"


def test_live_updates_send_detections_and_status(client: TestClient, kit: Kit) -> None:
    with client.websocket_connect(LIVE) as live:
        first = live.receive_json()
        assert first["type"] == "status"
        assert first["status"]["session"] == "stopped"

        kit.run_camera()
        messages = [live.receive_json() for _ in range(20)]

        frame = next(message for message in messages if message["type"] == "frame")
        assert (frame["width"], frame["height"]) == (64, 48)
        assert frame["detections"] == [
            {"class_name": "cup", "confidence": 0.9, "box": [1.0, 1.0, 5.0, 5.0]}
        ]
        assert any(
            message["type"] == "status" and message["status"]["session"] == "running"
            for message in messages
        )


# --- Memories ----------------------------------------------------------------------------


def test_snapshot_is_saved_and_can_be_opened(client: TestClient, kit: Kit) -> None:
    kit.run_camera()

    response = client.post("/api/v1/snapshots")

    assert response.status_code == 201
    memory = response.json()
    assert memory["reason"] == "manual"
    assert memory["faces_masked"] == 1
    assert client.get(f"/api/v1/memories/{memory['id']}").json() == memory
    picture = client.get(memory["image_url"])
    assert picture.headers["content-type"] == "image/jpeg"
    decoded = cv2.imdecode(np.frombuffer(picture.content, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (48, 64, 3)


def test_snapshot_needs_a_camera_and_saving(client: TestClient, kit: Kit) -> None:
    refused = client.post("/api/v1/snapshots")
    assert (refused.status_code, refused.json()["code"]) == (409, "camera_unavailable")

    client.patch("/api/v1/settings", json={"memory_enabled": False})
    kit.run_camera()

    refused = client.post("/api/v1/snapshots")
    assert (refused.status_code, refused.json()["code"]) == (409, "memory_disabled")


def test_newest_memory_comes_first(client: TestClient, kit: Kit) -> None:
    ids = [save(kit, "cup", ago=minutes(number)) for number in (3, 1, 2)]

    items = client.get("/api/v1/memories").json()["items"]

    assert [item["id"] for item in items] == [ids[1], ids[2], ids[0]]


def test_pages_neither_repeat_nor_skip_when_a_memory_arrives(client: TestClient, kit: Kit) -> None:
    # Two of them have the same time, so the time alone cannot be the cursor.
    expected = [save(kit, "cup", ago=minutes(number)) for number in (1, 2, 2, 3, 4)]
    seen: list[str] = []
    cursor = None
    for _ in range(3):
        query = {"limit": 2} | ({"cursor": cursor} if cursor else {})
        page = client.get("/api/v1/memories", params=query).json()
        seen += [item["id"] for item in page["items"]]
        cursor = page["next_cursor"]
        save(kit, "cup")

    assert cursor is None
    assert len(seen) == 5
    assert set(seen) == set(expected)


def test_memories_can_be_filtered(client: TestClient, kit: Kit) -> None:
    save(kit, "cup", ago=minutes(1))
    wanted = save(kit, "cup", "book", ago=minutes(10))
    save(kit, "book", ago=minutes(20))

    items = client.get(
        "/api/v1/memories",
        params={
            "object": "book",
            "from": (NOW - minutes(15)).isoformat(),
            "to": (NOW - minutes(5)).isoformat(),
        },
    ).json()["items"]

    assert [item["id"] for item in items] == [wanted]


@pytest.mark.parametrize(
    "query",
    [
        {"cursor": "nonsense"},
        {"cursor": "bm9uc2Vuc2U="},
        {"limit": 0},
        {"limit": 1000},
        {"from": "yesterday"},
        {"from": "2027-01-15T09:00:00"},
    ],
)
def test_invalid_query_is_explained(client: TestClient, query: dict[str, str | int]) -> None:
    response = client.get("/api/v1/memories", params=query)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


def test_unknown_memory(client: TestClient) -> None:
    for request in (client.get, client.delete):
        response = request("/api/v1/memories/none")
        assert (response.status_code, response.json()["code"]) == (404, "not_found")
    assert client.get("/api/v1/memories/none/image").status_code == 404
    assert client.get("/api/v1/nothing").json()["code"] == "not_found"


@pytest.mark.parametrize("body", [None, {}, {"confirm": "delete"}, {"confirm": True}])
def test_deleting_everything_needs_the_confirmation(
    client: TestClient, kit: Kit, body: dict[str, object] | None
) -> None:
    save(kit, "cup")

    response = client.request("DELETE", "/api/v1/memories", json=body)

    assert (response.status_code, response.json()["code"]) == (422, "invalid_request")
    assert kit.repo.count() == 1


def test_deleting_everything(client: TestClient, kit: Kit, tmp_path: Path) -> None:
    save(kit, "cup")

    response = client.request("DELETE", "/api/v1/memories", json={"confirm": "DELETE"})

    assert response.status_code == 204
    assert client.get("/api/v1/memories").json() == {"items": [], "next_cursor": None}
    assert not list((tmp_path / "snapshots").rglob("*.jpg"))


# --- Search ------------------------------------------------------------------------------


def test_japanese_search(client: TestClient, kit: Kit) -> None:
    event = save(kit, "cup")
    save(kit, "book")

    response = client.post("/api/v1/search", json={"text": "コーヒーカップを探して"}).json()

    assert response["intent"] == "find"
    assert response["answer"]["code"] == "found"
    assert response["answer"]["params"]["objects"] == ["cup"]
    (result,) = response["results"]
    assert result["memory"]["id"] == event
    assert (result["match_type"], result["is_weak"]) == ("detected", False)


def test_current_view_is_answered_from_the_camera(client: TestClient, kit: Kit) -> None:
    kit.run_camera()

    answer = client.post("/api/v1/search", json={"text": "What do you see?"}).json()["answer"]

    assert answer["code"] == "in_view"
    assert answer["params"]["object_counts"] == {"cup": 1}


@pytest.mark.parametrize("body", [{}, {"text": "私" * 501}, {"text": "cup", "limit": 0}])
def test_invalid_search_does_not_repeat_the_text(
    client: TestClient, body: dict[str, object]
) -> None:
    response = client.post("/api/v1/search", json=body)

    assert response.status_code == 422
    assert "私" not in response.text


# --- Settings ----------------------------------------------------------------------------


def test_settings_can_be_changed(client: TestClient, kit: Kit) -> None:
    save(kit, "cup")
    before = client.get("/api/v1/settings").json()
    assert before["preferences"]["locale"] == "en"
    assert before["storage"]["memories"] == 1
    assert before["storage"]["bytes"] > 100

    after = client.patch(
        "/api/v1/settings", json={"locale": "ja", "timezone": "Asia/Tokyo", "retention_days": 14}
    )

    assert after.status_code == 200
    assert after.json()["preferences"] == before["preferences"] | {
        "locale": "ja",
        "timezone": "Asia/Tokyo",
        "retention_days": 14,
    }
    assert (
        client.patch("/api/v1/settings", json={"timezone": None}).json()["preferences"]["timezone"]
        is None
    )


@pytest.mark.parametrize(
    "change",
    [
        {"timezone": "Mars/Base"},
        {"retention_days": 0},
        {"memory_enabled": None},
        {"port": 80},
        {"data_dir": "/"},
    ],
)
def test_invalid_settings_change_nothing(client: TestClient, change: dict[str, object]) -> None:
    before = client.get("/api/v1/settings").json()

    response = client.patch("/api/v1/settings", json=change)

    assert response.status_code == 422
    assert response.json()["code"] in ("invalid_request", "invalid_setting")
    assert client.get("/api/v1/settings").json() == before


# --- Export and metrics --------------------------------------------------------------------


def test_export_contains_pictures_and_data(client: TestClient, kit: Kit) -> None:
    ids = [save(kit, "cup", ago=minutes(number)) for number in range(3)]
    kit.memory.wait_until_saved()

    response = client.get("/api/v1/export")

    assert response.headers["content-type"] == "application/zip"
    assert "attachment" in response.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.testzip() is None
        data = json.loads(archive.read("memories.json"))
        assert [memory["id"] for memory in data["memories"]] == ids
        for memory in data["memories"]:
            assert archive.read(memory["image"]).startswith(b"\xff\xd8")
        assert data["sightings"] == []


def test_empty_export_is_a_valid_archive(client: TestClient) -> None:
    with zipfile.ZipFile(io.BytesIO(client.get("/api/v1/export").content)) as archive:
        assert archive.namelist() == ["memories.json"]


def test_metrics(client: TestClient, kit: Kit) -> None:
    kit.run_camera()
    save(kit, "cup")

    response = client.get("/metrics")

    assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
    lines = response.text.splitlines()
    assert 'aisc_component_ready{component="camera"} 1' in lines
    assert "aisc_dropped_events_total 0" in lines
    values = {line.split()[0]: float(line.split()[1]) for line in lines if line[:1] != "#"}
    assert values["aisc_inference_seconds_count"] > 0
    assert values["aisc_memories"] >= 1


def test_schema_describes_the_live_messages(client: TestClient) -> None:
    schema = client.get("/api/v1/openapi.json").json()

    assert {"FrameMessage", "StatusMessage", "Memory"} <= set(schema["components"]["schemas"])
    assert "/healthz" not in schema["paths"]
