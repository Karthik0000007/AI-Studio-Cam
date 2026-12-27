"""Builds the parts of the app from the settings. The command line and the server share this."""

from datetime import UTC, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo

from ai_studio_cam.adapters import yolox, yunet
from ai_studio_cam.adapters.faiss_index import FaissIndex
from ai_studio_cam.adapters.model_store import ModelStore, load_manifest
from ai_studio_cam.adapters.siglip2 import Siglip2Encoder
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.config import Paths, Settings
from ai_studio_cam.domain.events import EventSelector
from ai_studio_cam.runtime.embedding import Embedder
from ai_studio_cam.runtime.memory_worker import MemoryWorker, Retention

# Provisional: measured on public photos, see docs/EVALUATION.md. It fits SigLIP2 only.
WEAK_BELOW = 0.065


def model_store(paths: Paths) -> ModelStore:
    return ModelStore(paths.models, load_manifest())


def make_detector(settings: Settings, models: ModelStore) -> yolox.YoloxDetector:
    return yolox.YoloxDetector(
        lambda: models.path(settings.detector),
        yolox.INPUT_SIZES[settings.detector],
        settings.confidence,
        settings.nms_iou,
        settings.provider,
        detector_id=settings.detector,
    )


def make_embedder(paths: Paths, models: ModelStore) -> tuple[EventRepository, Embedder, FaissIndex]:
    encoder = Siglip2Encoder(
        lambda: models.path("siglip2_vision"),
        lambda: models.path("siglip2_text"),
        lambda: models.path("siglip2_tokenizer"),
    )
    files = SnapshotStore(paths.snapshots)
    repository = EventRepository(paths.db, files, encoder_id=encoder.id)
    index = FaissIndex()
    return repository, Embedder(repository, encoder, index, files), index


def make_retention(settings: Settings) -> Retention:
    return Retention(timedelta(days=settings.retention_days), settings.max_storage_mb * 1024 * 1024)


def make_memory(
    settings: Settings, repository: EventRepository, embedder: Embedder, models: ModelStore
) -> MemoryWorker:
    return MemoryWorker(
        repository,
        yunet.YunetMasker(lambda: models.path("yunet")),
        EventSelector(settings.cooldown_s),
        enabled=settings.memory_enabled,
        masking=settings.face_masking,
        retention=make_retention(settings),
        embedder=embedder,
    )


def user_zone(settings: Settings) -> tzinfo:
    if settings.timezone is not None:
        return ZoneInfo(settings.timezone)
    local = datetime.now(UTC).astimezone().tzinfo
    assert local is not None
    return local
