"""Exact similarity search in memory. SQLite keeps the vectors, so nothing is stored here."""

import threading
from collections.abc import Collection, Sequence
from typing import Any

import faiss
import numpy as np

from ai_studio_cam.domain.ports import Vector


class FaissIndex:
    """Holds L2-normalised vectors, so the inner product is the cosine similarity.

    The first vectors decide the dimension. Several threads may use one index.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._index: Any = None

    @property
    def size(self) -> int:
        with self._lock:
            return 0 if self._index is None else int(self._index.ntotal)

    def add(self, ids: Sequence[int], vectors: Vector) -> None:
        with self._lock:
            if self._index is None:
                self._index = self._filled(ids, vectors)
            else:
                self._check_length(vectors.shape[1])
                self._index.add_with_ids(vectors, np.asarray(ids, np.int64))

    def remove(self, ids: Sequence[int]) -> int:
        with self._lock:
            if self._index is None or not ids:
                return 0
            return int(self._index.remove_ids(np.asarray(ids, np.int64)))

    def search(
        self, vector: Vector, k: int, allowed_ids: Collection[int] | None = None
    ) -> list[tuple[int, float]]:
        """Return up to ``k`` ids with their scores, best first."""
        with self._lock:
            if self._index is None or (allowed_ids is not None and not allowed_ids):
                return []
            self._check_length(len(vector))
            parameters = None
            if allowed_ids is not None:
                wanted = np.fromiter(allowed_ids, np.int64, len(allowed_ids))
                selector = faiss.IDSelectorBatch(wanted)
                parameters = faiss.SearchParameters(sel=selector)  # type: ignore[call-arg]
            scores, ids = self._index.search(vector[None], k, params=parameters)
        return [
            (int(number), float(score))
            for number, score in zip(ids[0], scores[0], strict=True)
            if number != -1
        ]

    def rebuild(self, ids: Sequence[int], vectors: Vector) -> None:
        index = self._filled(ids, vectors) if len(ids) else None
        with self._lock:
            self._index = index

    @staticmethod
    def _filled(ids: Sequence[int], vectors: Vector) -> Any:
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
        index.add_with_ids(vectors, np.asarray(ids, np.int64))
        return index

    def _check_length(self, length: int) -> None:
        if length != self._index.d:
            raise ValueError(f"the index has vectors of length {self._index.d}, not {length}")
