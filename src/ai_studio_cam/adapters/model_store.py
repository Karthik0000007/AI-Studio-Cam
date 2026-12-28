"""Model files on disk, checked against the SHA-256 values in the manifest."""

import hashlib
import http.client
import os
import tempfile
import tomllib
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ai_studio_cam.domain.errors import DownloadFailed, ModelCorrupt, ModelMissing, NotFound

CHUNK = 1 << 20
TIMEOUT_S = 30


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    url: str
    sha256: str
    license: str
    suffix: str = ".onnx"
    extra: str | None = None
    """The optional part of the app that needs this model."""


def load_manifest() -> dict[str, ModelSpec]:
    package = Path(__file__).resolve().parents[1]
    installed = package / "manifest.toml"
    # A development checkout has the manifest only at its original place.
    path = installed if installed.is_file() else package.parents[1] / "models" / "manifest.toml"
    entries = tomllib.loads(path.read_text(encoding="utf-8"))
    return {model_id: ModelSpec(id=model_id, **entry) for model_id, entry in entries.items()}


class ModelStore:
    def __init__(self, folder: Path, manifest: Mapping[str, ModelSpec]) -> None:
        self._folder = folder
        self._manifest = manifest

    @property
    def specs(self) -> tuple[ModelSpec, ...]:
        return tuple(self._manifest.values())

    def spec(self, model_id: str) -> ModelSpec:
        try:
            return self._manifest[model_id]
        except KeyError:
            raise NotFound(f"there is no model named {model_id!r}") from None

    def path(self, model_id: str) -> Path:
        """Return a verified local file. This never uses the network."""
        spec = self.spec(model_id)
        path = self._file(model_id)
        if not path.is_file():
            raise ModelMissing(f"not installed, run: aisc models fetch {model_id}")
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != spec.sha256:
            raise ModelCorrupt(f"wrong checksum, run: aisc models fetch {model_id}")
        return path

    def fetch(self, model_id: str) -> Path:
        """Download the model unless a valid copy is already there."""
        try:
            return self.path(model_id)
        except (ModelMissing, ModelCorrupt):
            pass
        spec = self.spec(model_id)
        self._folder.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=f"{model_id}.", suffix=".part", dir=self._folder)
        partial = Path(name)
        try:
            with os.fdopen(handle, "wb") as file:
                digest = self._download(spec.url, file.write)
            if digest != spec.sha256:
                raise ModelCorrupt(f"the download of {model_id} has the wrong checksum")
            target = self._file(model_id)
            partial.replace(target)
            return target
        finally:
            partial.unlink(missing_ok=True)

    def _file(self, model_id: str) -> Path:
        return self._folder / f"{model_id}{self.spec(model_id).suffix}"

    @staticmethod
    def _download(url: str, write: Callable[[bytes], int]) -> str:
        digest = hashlib.sha256()
        received = 0
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
                expected = response.headers.get("Content-Length")
                while chunk := response.read(CHUNK):
                    received += len(chunk)
                    digest.update(chunk)
                    write(chunk)
        except (OSError, http.client.HTTPException) as error:
            raise DownloadFailed(f"could not download {url}: {error}") from error
        if expected is not None and received != int(expected):
            raise DownloadFailed(f"the download of {url} stopped after {received} bytes")
        return digest.hexdigest()
