import hashlib
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ai_studio_cam.adapters.model_store import ModelSpec, ModelStore, load_manifest
from ai_studio_cam.domain.errors import DownloadFailed, ModelCorrupt, ModelMissing, NotFound

CONTENT = b"model weights" * 1000


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/missing.onnx":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(CONTENT)))
        self.end_headers()
        self.wfile.write(CONTENT[:100] if self.path == "/cut.onnx" else CONTENT)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        yield f"http://127.0.0.1:{http.server_port}"
        http.shutdown()
        thread.join()


def make_store(folder: Path, url: str, content: bytes = CONTENT) -> ModelStore:
    spec = ModelSpec("m", url, hashlib.sha256(content).hexdigest(), "MIT")
    return ModelStore(folder / "models", {"m": spec})


def files(folder: Path) -> list[Path]:
    return [path for path in folder.rglob("*") if path.is_file()]


def test_fetched_model_is_verified_and_returned(server: str, tmp_path: Path) -> None:
    store = make_store(tmp_path, f"{server}/good.onnx")

    path = store.fetch("m")

    assert path.read_bytes() == CONTENT
    assert store.path("m") == path
    assert files(tmp_path) == [path]


def test_checksum_mismatch_deletes_the_partial_file(server: str, tmp_path: Path) -> None:
    store = make_store(tmp_path, f"{server}/good.onnx", content=b"something else")

    with pytest.raises(ModelCorrupt):
        store.fetch("m")

    assert files(tmp_path) == []


@pytest.mark.parametrize("name", ["cut.onnx", "missing.onnx"])
def test_failed_download_leaves_nothing_behind(server: str, tmp_path: Path, name: str) -> None:
    store = make_store(tmp_path, f"{server}/{name}")

    with pytest.raises(DownloadFailed):
        store.fetch("m")

    assert files(tmp_path) == []


def test_failed_download_keeps_an_existing_file(server: str, tmp_path: Path) -> None:
    store = make_store(tmp_path, f"{server}/cut.onnx")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.onnx").write_bytes(b"old")

    with pytest.raises(DownloadFailed):
        store.fetch("m")

    assert (tmp_path / "models" / "m.onnx").read_bytes() == b"old"


def test_valid_model_is_not_downloaded_again(server: str, tmp_path: Path) -> None:
    make_store(tmp_path, f"{server}/good.onnx").fetch("m")

    make_store(tmp_path, f"{server}/missing.onnx").fetch("m")


def test_corrupt_model_is_replaced(server: str, tmp_path: Path) -> None:
    store = make_store(tmp_path, f"{server}/good.onnx")
    store.fetch("m").write_bytes(b"damaged")

    assert store.fetch("m").read_bytes() == CONTENT


def test_path_never_opens_a_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("path() used the network")

    monkeypatch.setattr(socket, "socket", refuse)
    store = make_store(tmp_path, "http://127.0.0.1:9/m.onnx")

    with pytest.raises(ModelMissing, match="aisc models fetch m"):
        store.path("m")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.onnx").write_bytes(b"damaged")
    with pytest.raises(ModelCorrupt):
        store.path("m")


def test_unknown_model_is_not_found(tmp_path: Path) -> None:
    with pytest.raises(NotFound):
        make_store(tmp_path, "http://127.0.0.1:9/m.onnx").path("other")


def test_manifest_lists_the_planned_models() -> None:
    manifest = load_manifest()

    assert set(manifest) == {
        "yolox_s",
        "yolox_tiny",
        "yunet",
        "siglip2_vision",
        "siglip2_text",
        "siglip2_tokenizer",
        "whisper_encoder",
        "whisper_decoder",
        "whisper_tokens",
        "reazon_encoder",
        "reazon_decoder",
        "reazon_joiner",
        "reazon_tokens",
    }
    for spec in manifest.values():
        assert spec.url.startswith("https://")
        assert len(spec.sha256) == 64
        assert spec.license in {"Apache-2.0", "MIT"}


def test_speech_models_are_only_downloaded_on_request() -> None:
    optional = {name for name, spec in load_manifest().items() if spec.extra}

    assert optional == {name for name in load_manifest() if name.startswith(("whisper", "reazon"))}
