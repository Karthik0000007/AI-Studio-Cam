"""Streams every memory as a zip file, without building it in memory or on disk."""

import json
import zipfile
from collections.abc import Iterator
from typing import Any

from ai_studio_cam.adapters.sqlite_repo import to_text
from ai_studio_cam.domain.errors import NotFound
from ai_studio_cam.domain.types import MemoryEvent
from ai_studio_cam.runtime.studio import Studio

PAGE = 100


class _Outbox:
    """A file that can only be written. What was written is collected with ``take``."""

    def __init__(self) -> None:
        self._chunks: list[bytes] = []

    def write(self, data: bytes) -> int:
        self._chunks.append(bytes(data))
        return len(data)

    def flush(self) -> None: ...
    def close(self) -> None: ...

    def take(self) -> bytes:
        data = b"".join(self._chunks)
        self._chunks.clear()
        return data


def export(studio: Studio) -> Iterator[bytes]:
    outbox = _Outbox()
    memories: list[dict[str, Any]] = []
    # The pictures are already compressed.
    with zipfile.ZipFile(outbox, "w", zipfile.ZIP_STORED) as archive:
        for event in _every_event(studio):
            name = f"images/{event.captured_at:%Y%m%d-%H%M%S}-{event.id}.jpg"
            try:
                picture = studio.store.open(event.image_path)
            except NotFound:
                continue  # deleted since the export began
            archive.writestr(name, picture)
            memories.append(_describe(event, name))
            yield outbox.take()
        sightings = [
            {
                "class_name": seen.class_name,
                "first_seen": to_text(seen.first_seen),
                "last_seen": to_text(seen.last_seen),
            }
            for seen in studio.repository.sightings()
        ]
        content = {"memories": memories, "sightings": sightings}
        archive.writestr(
            "memories.json",
            json.dumps(content, ensure_ascii=False, indent=2),
            zipfile.ZIP_DEFLATED,
        )
    yield outbox.take()


def _every_event(studio: Studio) -> Iterator[MemoryEvent]:
    before = None
    while events := studio.repository.page(PAGE, before=before):
        yield from events
        before = (events[-1].captured_at, events[-1].id)


def _describe(event: MemoryEvent, image: str) -> dict[str, Any]:
    return {
        "id": event.id,
        "captured_at": to_text(event.captured_at),
        "reason": event.reason.value,
        "image": image,
        "faces_masked": event.faces_masked,
        "detector": event.detector_id,
        "detections": [
            {
                "class_name": found.class_name,
                "confidence": round(found.confidence, 3),
                "box": [found.bbox.x1, found.bbox.y1, found.bbox.x2, found.bbox.y2],
            }
            for found in event.detections
        ],
    }
