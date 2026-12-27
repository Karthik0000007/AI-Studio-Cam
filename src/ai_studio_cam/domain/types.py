"""Values shared by every part of the app. Each one validates itself."""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

type Image = NDArray[np.uint8]


class EventReason(StrEnum):
    MANUAL = "manual"
    OBJECT_APPEARED = "object_appeared"
    OBJECT_REMOVED = "object_removed"
    SCENE_CHANGED = "scene_changed"


class ComponentState(StrEnum):
    DISABLED = "disabled"
    STARTING = "starting"
    READY = "ready"
    DEGRADED = "degraded"
    FAILED = "failed"


def _require_utc(name: str, value: datetime) -> None:
    if value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be an aware UTC time")


@dataclass(frozen=True, slots=True)
class BBox:
    """Pixels in the original frame."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("box corners must be finite")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("a box needs x2 > x1 and y2 > y1")


@dataclass(frozen=True, slots=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox

    def __post_init__(self) -> None:
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class Frame:
    """One BGR camera image. The pixels are left out of ``repr`` so logs cannot contain them."""

    frame_id: int
    image: Image = field(repr=False, compare=False)
    captured_at: datetime
    monotonic_s: float

    def __post_init__(self) -> None:
        _require_utc("captured_at", self.captured_at)
        if self.image.dtype != np.uint8 or self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError("a frame needs a height x width x 3 uint8 image")
        if self.image.size == 0:
            raise ValueError("a frame needs at least one pixel")


@dataclass(frozen=True, slots=True)
class FrameResult:
    frame: Frame
    detections: tuple[Detection, ...]
    inference_ms: float
    detector_id: str


@dataclass(frozen=True, slots=True)
class MemoryEvent:
    id: str
    captured_at: datetime
    reason: EventReason
    image_path: str
    width: int
    height: int
    faces_masked: int
    detector_id: str
    detections: tuple[Detection, ...]

    def __post_init__(self) -> None:
        _require_utc("captured_at", self.captured_at)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.faces_masked < 0:
            raise ValueError("faces_masked cannot be negative")


@dataclass(frozen=True, slots=True)
class Sighting:
    class_name: str
    first_seen: datetime
    last_seen: datetime
    last_event_id: str | None

    def __post_init__(self) -> None:
        _require_utc("first_seen", self.first_seen)
        _require_utc("last_seen", self.last_seen)
        if self.last_seen < self.first_seen:
            raise ValueError("last_seen cannot be before first_seen")


@dataclass(frozen=True, slots=True)
class Candidate:
    """A memory that passes the filters of a search."""

    event_id: str
    embedding_id: int | None
    """None while there is no vector for it."""


@dataclass(frozen=True, slots=True)
class PendingEmbedding:
    """A memory that still needs a vector."""

    id: int
    image_path: str


@dataclass(frozen=True, slots=True)
class ComponentStatus:
    name: str
    state: ComponentState
    code: str | None
    detail: str | None
    since: datetime

    def __post_init__(self) -> None:
        _require_utc("since", self.since)


@dataclass(frozen=True, slots=True)
class SourceInfo:
    """What a frame source delivers, which may differ from what was requested."""

    name: str
    width: int
    height: int
    fps: float | None
