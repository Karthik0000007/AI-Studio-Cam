"""``aisc doctor``: the state of every component and how to fix what is wrong."""

import tempfile
from datetime import UTC, datetime
from pathlib import Path

from ai_studio_cam.adapters.camera import make_source
from ai_studio_cam.adapters.model_store import ModelStore, load_manifest
from ai_studio_cam.config import Paths, Settings
from ai_studio_cam.domain.errors import StorageUnavailable
from ai_studio_cam.domain.types import ComponentState, ComponentStatus
from ai_studio_cam.runtime.component import Component, ComponentRegistry
from ai_studio_cam.voice.asr import Voice

FIXES = {
    "not_checked": "Run: aisc doctor --camera",
    "camera_unavailable": "Close other apps that use the camera, or run: aisc cameras",
    "storage_unavailable": "Check that you can write to the data folder, or set AISC_DATA_DIR.",
    "internal_error": "This is a bug. Please report it with the message above.",
}


class StorageCheck(Component):
    def __init__(self, folder: Path) -> None:
        super().__init__("storage")
        self._folder = folder

    def on_start(self) -> None:
        try:
            self._folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=self._folder) as file:
                file.write(b"test")
        except OSError as error:
            raise StorageUnavailable(f"cannot write to {self._folder}: {error}") from error


class ModelCheck(Component):
    def __init__(self, store: ModelStore, model_id: str) -> None:
        super().__init__(model_id)
        self._store = store

    def on_start(self) -> None:
        self._store.path(self.name)


class CameraCheck(Component):
    def __init__(self, settings: Settings) -> None:
        super().__init__("camera")
        self._source = make_source(settings.source, settings.width, settings.height)

    def on_start(self) -> None:
        self._source.open()

    def on_stop(self) -> None:
        self._source.close()


def diagnose(settings: Settings, *, camera: bool = False) -> tuple[ComponentStatus, ...]:
    """Check every component. The camera, whose light goes on, only when asked to."""
    paths = Paths.from_data_dir(settings.data_dir)
    store = ModelStore(paths.models, load_manifest())
    registry = ComponentRegistry()
    registry.register(StorageCheck(paths.data_dir))
    registry.register(ModelCheck(store, settings.detector))
    if settings.face_masking:
        registry.register(ModelCheck(store, "yunet"))
    for name in ("siglip2_vision", "siglip2_text", "siglip2_tokenizer"):
        registry.register(ModelCheck(store, name))
    registry.register(Voice(store.path))
    if camera:
        registry.register(CameraCheck(settings))
    registry.start_all()
    statuses = registry.statuses()
    registry.stop_all()
    if not camera:
        statuses += (
            ComponentStatus(
                "camera", ComponentState.DISABLED, "not_checked", None, datetime.now(UTC)
            ),
        )
    return statuses


def report(statuses: tuple[ComponentStatus, ...]) -> tuple[str, bool]:
    """Return the text to print and whether everything is healthy."""
    lines = []
    for status in statuses:
        lines.append(f"{status.name:<12} {status.state.value:<9} {status.code or ''}".rstrip())
        if status.code:
            if status.detail:
                lines.append(f"  {status.detail}")
            if fix := FIXES.get(status.code):
                lines.append(f"  {fix}")
    healthy = all(
        status.state in (ComponentState.READY, ComponentState.DISABLED) for status in statuses
    )
    return "\n".join(lines), healthy
