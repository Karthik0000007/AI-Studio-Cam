import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
from fakes import wait_until
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from studio_kit import LIVE, ORIGIN, PORT, Kit

from ai_studio_cam.api.app import Server, open_socket
from ai_studio_cam.domain.errors import PortInUse


@pytest.fixture
def kit(tmp_path: Path) -> Kit:
    return Kit(tmp_path)


@pytest.fixture
def client(kit: Kit) -> Iterator[TestClient]:
    with kit.client() as client:
        yield client


@pytest.fixture
def event_id(client: TestClient, kit: Kit) -> str:
    kit.run_camera()
    return kit.studio.snapshot().id


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Origin": "http://localhost:3000"},
        {"Origin": "https://127.0.0.1:8765"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
    ],
)
def test_other_sites_cannot_delete(
    client: TestClient, kit: Kit, event_id: str, headers: dict[str, str]
) -> None:
    response = client.delete(f"/api/v1/memories/{event_id}", headers=headers)

    assert response.status_code == 403
    assert response.json()["code"] == "request_refused"
    assert kit.repo.get(event_id).id == event_id


@pytest.mark.parametrize("origin", [ORIGIN, f"http://localhost:{PORT}"])
def test_the_app_itself_can_delete(
    client: TestClient, kit: Kit, event_id: str, origin: str
) -> None:
    headers = {"Origin": origin, "Sec-Fetch-Site": "same-origin"}

    assert client.delete(f"/api/v1/memories/{event_id}", headers=headers).status_code == 204
    assert kit.repo.count() == 0


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_other_sites_cannot_embed_the_video(client: TestClient, site: str) -> None:
    response = client.get("/api/v1/stream.mjpg", headers={"Sec-Fetch-Site": site})

    assert response.status_code == 403


@pytest.mark.parametrize("path", ["/", "/healthz", "/api/v1/status"])
@pytest.mark.parametrize(
    "host", ["evil.example", f"evil.example:{PORT}", "127.0.0.1:1", "127.0.0.1", f"[::1]:{PORT}"]
)
def test_unknown_host_is_refused(client: TestClient, path: str, host: str) -> None:
    response = client.get(path, headers={"Host": host})

    assert response.status_code == 400
    assert response.json()["code"] == "request_refused"


@pytest.mark.parametrize(
    "headers", [{"Origin": "https://evil.example"}, {"Host": f"evil.example:{PORT}"}]
)
def test_other_sites_cannot_open_a_websocket(client: TestClient, headers: dict[str, str]) -> None:
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(LIVE, headers=headers),
    ):
        pass


def test_the_app_itself_can_open_a_websocket(client: TestClient) -> None:
    with client.websocket_connect(LIVE, headers={"Origin": ORIGIN}) as live:
        assert live.receive_json()["type"] == "status"


def test_no_response_allows_other_sites(client: TestClient) -> None:
    response = client.options(
        "/api/v1/status",
        headers={"Origin": ORIGIN, "Access-Control-Request-Method": "DELETE"},
    )
    status = client.get("/api/v1/status")

    for headers in (response.headers, status.headers):
        assert not [name for name in headers if name.startswith("access-control-")]
    assert status.headers["cross-origin-resource-policy"] == "same-origin"
    assert status.headers["x-content-type-options"] == "nosniff"
    assert status.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in status.headers["content-security-policy"]


def test_process_is_alive_before_it_is_ready(client: TestClient, kit: Kit) -> None:
    assert client.get("/healthz").status_code == 200
    waiting = client.get("/readyz")
    assert waiting.status_code == 503
    assert waiting.json() == {"ready": False, "waiting_for": ["camera", "detector"]}

    kit.run_camera()

    ready = client.get("/readyz")
    assert (ready.status_code, ready.json()) == (200, {"ready": True, "waiting_for": []})


def test_server_listens_on_this_computer_only(kit: Kit) -> None:
    listener = open_socket(0)
    host, port = listener.getsockname()
    server = Server(kit.app, listener)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        wait_until(lambda: server.started)
        # The app expects another port, so this shows that the host check also runs here.
        with pytest.raises(urllib.error.HTTPError, match="400") as refused:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5)
        refused.value.close()
        assert host == "127.0.0.1"
        for info in socket.getaddrinfo(socket.gethostname(), port, socket.AF_INET):
            address = str(info[4][0])
            if not address.startswith("127."):
                with pytest.raises(OSError), socket.create_connection((address, port), 0.5):
                    pass
    finally:
        server.should_exit = True
        thread.join(10)
    assert not thread.is_alive()


def test_port_in_use_is_reported() -> None:
    with open_socket(0) as listener, pytest.raises(PortInUse, match="AISC_PORT"):
        open_socket(listener.getsockname()[1])
