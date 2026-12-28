"""Turns saved memories into vectors, so that they can be found by meaning.

The memory worker calls this in its own thread, and only when no snapshot is waiting.
"""

import logging
from typing import Protocol

import cv2
import numpy as np

from ai_studio_cam.domain.errors import StorageDamaged
from ai_studio_cam.domain.ports import EmbeddingEncoder, Vector, VectorIndex
from ai_studio_cam.domain.types import ComponentState, ComponentStatus, Image, PendingEmbedding
from ai_studio_cam.runtime.component import StatusCell, error_code

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
STORAGE_PAUSE_S = 60.0


class EmbeddingRepository(Protocol):
    def queue_missing_embeddings(self) -> None: ...
    def ready_embeddings(self) -> tuple[list[int], Vector]: ...
    def ready_embedding_ids(self) -> set[int]: ...
    def next_pending_embedding(self) -> PendingEmbedding | None: ...
    def save_embedding(self, embedding_id: int, vector: Vector) -> bool: ...
    def embedding_failed(self, embedding_id: int, code: str, max_attempts: int) -> None: ...


class ImageFiles(Protocol):
    def open(self, relative: str) -> bytes: ...


class Embedder:
    def __init__(
        self,
        repository: EmbeddingRepository,
        encoder: EmbeddingEncoder,
        index: VectorIndex,
        files: ImageFiles,
    ) -> None:
        self._repository = repository
        self._encoder = encoder
        self._index = index
        self._files = files
        self._status = StatusCell("encoder")
        self._indexed: set[int] = set()

    def status(self) -> ComponentStatus:
        return self._status.get()

    def encode_text(self, text: str) -> Vector | None:
        """Return None while the model is not available. Any thread may call this."""
        if self._status.get().state is not ComponentState.READY:
            return None
        return self._encoder.encode_text(text)

    def prepare(self) -> None:
        """Fill the index from the database. This does not need the model."""
        self._status.set(ComponentState.STARTING)
        self._repository.queue_missing_embeddings()
        ids, vectors = self._repository.ready_embeddings()
        self._index.rebuild(ids, vectors)
        self._indexed = set(ids)

    def close(self) -> None:
        self._status.set(ComponentState.DISABLED)

    def forget_deleted(self) -> None:
        """Drop the vectors whose rows are gone."""
        gone = self._indexed - self._repository.ready_embedding_ids()
        self._index.remove(sorted(gone))
        self._indexed -= gone

    def step(self) -> float | None:
        """Do one piece of work. Return the seconds until the next one, or None if done."""
        state = self._status.get().state
        if state is ComponentState.STARTING:
            self.load()
            return 0
        if state is not ComponentState.READY:
            return None
        try:
            return 0 if self._embed_next() else None
        except Exception:
            # The database or disk has a problem, which does not make the memory unusable.
            logger.exception("an embedding was not saved")
            return STORAGE_PAUSE_S

    def load(self) -> None:
        """Load the model, or end as ``failed``. This never raises."""
        try:
            self._encoder.load()
        except Exception as error:
            self._status.set(ComponentState.FAILED, error_code(error), str(error))
        else:
            self._status.set(ComponentState.READY)

    def _embed_next(self) -> bool:
        pending = self._repository.next_pending_embedding()
        if pending is None:
            return False
        try:
            vector = self._encoder.encode_image(self._read(pending.image_path))
        except Exception as error:
            logger.warning("an image was not encoded (%s)", type(error).__name__)
            self._repository.embedding_failed(pending.id, error_code(error), MAX_ATTEMPTS)
            return True
        # False if the memory was deleted in the meantime.
        if self._repository.save_embedding(pending.id, vector):
            self._index.add([pending.id], vector[None])
            self._indexed.add(pending.id)
        return True

    def _read(self, path: str) -> Image:
        data = np.frombuffer(self._files.open(path), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise StorageDamaged("a snapshot cannot be decoded")
        return np.asarray(image, np.uint8)
