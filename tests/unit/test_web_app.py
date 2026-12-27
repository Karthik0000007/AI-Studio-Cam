"""The server delivers the built web app."""

import mimetypes
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from studio_kit import ORIGIN, PORT, Kit

from ai_studio_cam.api.app import create_app


def client(tmp_path: Path, web: Path | None) -> TestClient:
    return TestClient(create_app(Kit(tmp_path / "data").studio, PORT, web), base_url=ORIGIN)


@pytest.fixture
def web(tmp_path: Path) -> Path:
    folder = tmp_path / "dist"
    (folder / "assets").mkdir(parents=True)
    (folder / "index.html").write_text("<title>the app</title>", encoding="utf-8")
    (folder / "assets" / "index-abc.js").write_text("run()", encoding="utf-8")
    (tmp_path / "private.txt").write_text("private", encoding="utf-8")
    return folder


def test_the_address_of_the_server_shows_the_app(tmp_path: Path, web: Path) -> None:
    response = client(tmp_path, web).get("/")

    assert response.status_code == 200
    assert "the app" in response.text
    assert "default-src 'self'" in response.headers["content-security-policy"]
    # Otherwise the browser could keep showing the old app after an update.
    assert response.headers["cache-control"] == "no-cache"


def test_scripts_run_even_if_windows_calls_them_text(
    tmp_path: Path, web: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python reads file types from the registry, where other programs may have changed them."""
    monkeypatch.setitem(mimetypes.types_map, ".js", "text/plain")
    if mimetypes._db is not None:  # type: ignore[attr-defined]
        monkeypatch.setitem(mimetypes._db.types_map[True], ".js", "text/plain")  # type: ignore[attr-defined]

    response = client(tmp_path, web).get("/assets/index-abc.js")

    assert response.text == "run()"
    assert response.headers["content-type"].startswith("text/javascript")


@pytest.mark.parametrize("path", ["/missing", "/../private.txt", "/%2e%2e/private.txt"])
def test_only_files_of_the_app_are_served(tmp_path: Path, web: Path, path: str) -> None:
    response = client(tmp_path, web).get(path)

    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_the_api_is_not_hidden_by_the_app(tmp_path: Path, web: Path) -> None:
    app = client(tmp_path, web)

    assert app.get("/healthz").status_code == 200
    assert app.get("/api/v1/status").json()["session"] == "stopped"
    assert app.get("/api/v1/missing").json()["code"] == "not_found"


def test_without_a_build_the_page_says_how_to_make_one(tmp_path: Path) -> None:
    response = client(tmp_path, None).get("/")

    assert response.status_code == 200
    assert "npm run build" in response.text
