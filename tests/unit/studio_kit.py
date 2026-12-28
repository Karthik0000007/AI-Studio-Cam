"""A complete app over a temporary folder, with a fake camera and fake models."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from fakes import FakeDetector, FakeEncoder, FakeMasker, FakeSource, wait_until
from fastapi.testclient import TestClient

from ai_studio_cam.adapters.faiss_index import FaissIndex
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.api.app import create_app
from ai_studio_cam.config import Settings
from ai_studio_cam.domain.events import EventSelector
from ai_studio_cam.domain.ports import Detector, EmbeddingEncoder, FrameSource
from ai_studio_cam.domain.types import ComponentState
from ai_studio_cam.runtime.embedding import Embedder
from ai_studio_cam.runtime.memory_worker import MemoryWorker
from ai_studio_cam.runtime.studio import Studio
from ai_studio_cam.voice.asr import Voice

PORT = 8765
ORIGIN = f"http://127.0.0.1:{PORT}"
# The test client would otherwise use another host for WebSockets.
LIVE = f"ws://127.0.0.1:{PORT}/api/v1/live"


class Kit:
    def __init__(
        self,
        folder: Path,
        *,
        memory_enabled: bool = True,
        source: FrameSource | None = None,
        detector: Detector | None = None,
        encoder: EmbeddingEncoder | None = None,
        voice: Voice | None = None,
    ) -> None:
        self.fake_source = FakeSource(interval_s=0.005)
        self.source = source or self.fake_source
        self.detector = detector or FakeDetector()
        self.masker = FakeMasker()
        self.encoder = encoder or FakeEncoder()
        self.settings = Settings(data_dir=folder, memory_enabled=memory_enabled, timezone="UTC")
        store = SnapshotStore(folder / "snapshots")
        self.repo = EventRepository(folder / "memory.db", store, encoder_id="fake")
        self.index = FaissIndex()
        self.embedder = Embedder(self.repo, self.encoder, self.index, store)
        self.memory = MemoryWorker(
            self.repo, self.masker, EventSelector(3600), embedder=self.embedder
        )
        self.studio = Studio(
            self.settings,
            repository=self.repo,
            store=store,
            memory=self.memory,
            embedder=self.embedder,
            index=self.index,
            voice=voice or Voice(Path, is_installed=lambda: False),
            make_source=lambda settings: self.source,
            detector=self.detector,
            weak_below=0.5,
            now=lambda: datetime.now(UTC),
        )
        self.app = create_app(self.studio, PORT)

    def client(self) -> TestClient:
        return TestClient(self.app, base_url=ORIGIN)

    def run_camera(self) -> None:
        self.studio.start_session()
        wait_until(lambda: self.studio.view() is not None)

    def state(self, name: str) -> ComponentState:
        return {status.name: status.state for status in self.studio.statuses()}[name]


type MakeKit = Callable[..., Kit]
