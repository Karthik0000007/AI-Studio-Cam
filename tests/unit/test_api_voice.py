import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from studio_kit import Kit

from ai_studio_cam.voice.asr import MAX_SECONDS, SAMPLE_RATE, Language, Samples, Voice

SPEECH = (np.sin(np.arange(SAMPLE_RATE) / 10) * 8000).astype("<i2").tobytes()


class Heard:
    """What the recogniser says it heard."""

    text = ""
    language: Language | None = None
    samples: Samples | None = None

    def voice(self) -> Voice:
        def load(language: Language, model: object) -> object:
            def recognise(samples: Samples) -> str:
                self.language, self.samples = language, samples
                return self.text

            return recognise

        return Voice(Path, load=load, is_installed=lambda: True)  # type: ignore[arg-type]


@pytest.fixture
def heard() -> Heard:
    return Heard()


@pytest.fixture
def kit(tmp_path: Path, heard: Heard) -> Kit:
    return Kit(tmp_path, voice=heard.voice())


@pytest.fixture
def client(kit: Kit) -> Iterator[TestClient]:
    with kit.client() as client:
        yield client


def say(client: TestClient, language: str = "en", data: bytes = SPEECH) -> dict[str, object]:
    response = client.post(f"/api/v1/voice?language={language}", content=data)
    assert response.status_code == 200, response.text
    answer: dict[str, object] = response.json()
    return answer


def test_a_spoken_question_is_answered(client: TestClient, kit: Kit, heard: Heard) -> None:
    kit.run_camera()
    kit.studio.snapshot()
    heard.text = "Where is my cup?"

    answer = say(client)

    typed = client.post("/api/v1/search", json={"text": heard.text}).json()
    assert (answer["transcript"], answer["action"]) == ("Where is my cup?", "search")
    assert answer["search"]["answer"]["code"] == "last_seen"  # type: ignore[index]
    assert answer["search"]["results"] == typed["results"]  # type: ignore[index]
    assert heard.language == "en"
    assert heard.samples is not None
    assert (heard.samples.dtype, heard.samples.shape) == (np.float32, (SAMPLE_RATE,))
    assert 0.2 < heard.samples.max() < 0.3


def test_the_camera_is_paused(client: TestClient, kit: Kit, heard: Heard) -> None:
    kit.run_camera()
    heard.text = "カメラを止めて"

    answer = say(client, "ja")

    assert (answer["action"], answer["search"]) == ("pause_camera", None)
    assert client.get("/api/v1/status").json()["session"] == "paused"


@pytest.mark.parametrize("text", ["Delete everything.", "全部消して", "Delete my cup."])
def test_voice_never_deletes(client: TestClient, kit: Kit, heard: Heard, text: str) -> None:
    kit.run_camera()
    kit.studio.snapshot()
    kit.studio.pause_session()
    kit.memory.wait_until_saved()
    before = kit.repo.count()
    heard.text = text

    answer = say(client)

    assert answer["action"] in ("confirm_delete_all", "unknown")
    kit.memory.wait_until_saved()
    assert kit.repo.count() == before > 0


def test_an_unknown_request_does_not_describe_the_view(
    client: TestClient, kit: Kit, heard: Heard
) -> None:
    kit.run_camera()
    heard.text = "Tell me a joke."

    assert say(client) == {"transcript": "Tell me a joke.", "action": "unknown", "search": None}


def test_silence_is_an_empty_unknown_request(client: TestClient) -> None:
    answer = say(client, data=bytes(SAMPLE_RATE))

    assert answer == {"transcript": "", "action": "unknown", "search": None}


def test_a_recording_that_is_too_long_is_refused(client: TestClient, heard: Heard) -> None:
    data = bytes((MAX_SECONDS + 1) * SAMPLE_RATE * 2 + 2)

    response = client.post("/api/v1/voice?language=en", content=data)

    assert (response.status_code, response.json()["code"]) == (422, "invalid_request")
    assert heard.samples is None


@pytest.mark.parametrize(("language", "data"), [("fr", SPEECH), ("en", b"\0" * 9999)])
def test_invalid_requests_are_refused(client: TestClient, language: str, data: bytes) -> None:
    response = client.post(f"/api/v1/voice?language={language}", content=data)

    assert (response.status_code, response.json()["code"]) == (422, "invalid_request")


def test_other_sites_cannot_use_it(client: TestClient, heard: Heard) -> None:
    headers = {"Origin": "https://evil.example"}

    response = client.post("/api/v1/voice?language=en", content=SPEECH, headers=headers)

    assert response.status_code == 403
    assert heard.samples is None


def test_without_voice_the_answer_says_so(tmp_path: Path) -> None:
    with Kit(tmp_path).client() as client:
        response = client.post("/api/v1/voice?language=en", content=SPEECH)

    assert (response.status_code, response.json()["code"]) == (409, "voice_not_installed")


def test_nothing_that_was_said_is_kept(
    client: TestClient,
    heard: Heard,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    heard.text = "Where is my secret cup?"
    before = {path for path in tmp_path.rglob("*") if path.is_file()}

    say(client)

    assert {path for path in tmp_path.rglob("*") if path.is_file()} == before
    assert "secret" not in caplog.text
    assert all(b"secret" not in path.read_bytes() for path in before if path.suffix == ".db")
