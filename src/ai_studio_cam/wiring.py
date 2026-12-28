"""Builds the parts of the app from the settings. The command line and the server share this."""

from datetime import UTC, datetime

from ai_studio_cam.adapters import yolox, yunet
from ai_studio_cam.adapters.camera import make_source
from ai_studio_cam.adapters.faiss_index import FaissIndex
from ai_studio_cam.adapters.model_store import ModelStore, load_manifest
from ai_studio_cam.adapters.siglip2 import Siglip2Encoder
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.config import Paths, Settings
from ai_studio_cam.domain.events import EventSelector
from ai_studio_cam.runtime.embedding import Embedder
from ai_studio_cam.runtime.memory_worker import MemoryWorker
from ai_studio_cam.runtime.studio import Studio, retention_of
from ai_studio_cam.voice.asr import Voice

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


def make_memory(
    settings: Settings, repository: EventRepository, embedder: Embedder, models: ModelStore
) -> MemoryWorker:
    return MemoryWorker(
        repository,
        yunet.YunetMasker(lambda: models.path("yunet")),
        EventSelector(settings.cooldown_s),
        enabled=settings.memory_enabled,
        masking=settings.face_masking,
        retention=retention_of(settings),
        embedder=embedder,
    )


def make_voice(models: ModelStore) -> Voice:
    return Voice(models.path)


def make_studio(settings: Settings) -> Studio:
    paths = Paths.from_data_dir(settings.data_dir)
    models = model_store(paths)
    repository, embedder, index = make_embedder(paths, models)
    return Studio(
        settings,
        repository=repository,
        store=SnapshotStore(paths.snapshots),
        memory=make_memory(settings, repository, embedder, models),
        embedder=embedder,
        index=index,
        voice=make_voice(models),
        make_source=lambda chosen: make_source(chosen.source, chosen.width, chosen.height),
        detector=make_detector(settings, models),
        weak_below=WEAK_BELOW,
        now=lambda: datetime.now(UTC),
    )
