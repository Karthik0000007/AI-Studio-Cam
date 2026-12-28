"""Decides which moments are worth saving. Pure logic: no I/O and no clock."""

from collections import Counter, deque

import numpy as np
from numpy.typing import NDArray

from ai_studio_cam.domain.types import EventReason, FrameResult, Image

type Thumbnail = NDArray[np.float32]

PRESENT_WINDOW = 5
PRESENT_COUNT = 3
ABSENT_AFTER = 10
SCENE_THRESHOLD = 0.12
THUMBNAIL_HEIGHT, THUMBNAIL_WIDTH = 36, 64
_SAMPLES = 4
_BGR_TO_GREY = np.array([0.114, 0.587, 0.299], np.float32)


def thumbnail(image: Image) -> Thumbnail:
    """Return a small, blurred grey image with values from 0 to 1."""
    height, width = image.shape[:2]
    # Reading a few pixels per cell is much faster than averaging the whole image.
    rows = np.arange(THUMBNAIL_HEIGHT * _SAMPLES) * height // (THUMBNAIL_HEIGHT * _SAMPLES)
    columns = np.arange(THUMBNAIL_WIDTH * _SAMPLES) * width // (THUMBNAIL_WIDTH * _SAMPLES)
    grey = image[np.ix_(rows, columns)].astype(np.float32) @ _BGR_TO_GREY / 255
    cells = grey.reshape(THUMBNAIL_HEIGHT, _SAMPLES, THUMBNAIL_WIDTH, _SAMPLES).mean((1, 3))
    padded = np.pad(cells, 1, mode="edge")
    blurred = np.zeros_like(cells)
    for row in range(3):
        for column in range(3):
            blurred += padded[row : row + THUMBNAIL_HEIGHT, column : column + THUMBNAIL_WIDTH]
    return np.asarray(blurred / 9, np.float32)


def scene_difference(a: Thumbnail, b: Thumbnail) -> float:
    return float(np.abs(a - b).mean())


class Presence:
    """Smooths detections, so that one missed or false detection changes nothing."""

    def __init__(self) -> None:
        self._recent: deque[frozenset[str]] = deque(maxlen=ABSENT_AFTER)
        self._present: set[str] = set()

    @property
    def present(self) -> frozenset[str]:
        return frozenset(self._present)

    def update(self, classes: frozenset[str]) -> None:
        self._recent.append(classes)
        counts = Counter(name for seen in list(self._recent)[-PRESENT_WINDOW:] for name in seen)
        self._present.update(name for name, count in counts.items() if count >= PRESENT_COUNT)
        if len(self._recent) == ABSENT_AFTER:
            self._present.intersection_update(frozenset().union(*self._recent))


class EventSelector:
    def __init__(self, cooldown_s: float) -> None:
        self._cooldown_s = cooldown_s
        self.reset()

    def reset(self) -> None:
        self._presence = Presence()
        self._saved_classes: frozenset[str] = frozenset()
        self._saved_scene: Thumbnail | None = None
        self._saved_at_s: float | None = None

    def observe(self, result: FrameResult) -> EventReason | None:
        """Return why this result should be saved, or None."""
        self._presence.update(frozenset(found.class_name for found in result.detections))
        if self._saved_scene is None:
            # Nothing is saved yet, so later scenes are compared with the first one.
            self._saved_scene = thumbnail(result.frame.image)
        if (
            self._saved_at_s is not None
            and result.frame.monotonic_s - self._saved_at_s < self._cooldown_s
        ):
            return None
        scene = thumbnail(result.frame.image)
        reason = self._change(scene)
        if reason is not None:
            self._remember(result, scene)
        return reason

    def manual(self, result: FrameResult) -> EventReason:
        """Accept a snapshot the user asked for. It becomes the new point of comparison."""
        self._remember(result, thumbnail(result.frame.image))
        return EventReason.MANUAL

    def _change(self, scene: Thumbnail) -> EventReason | None:
        if self._presence.present - self._saved_classes:
            return EventReason.OBJECT_APPEARED
        if self._saved_classes - self._presence.present:
            return EventReason.OBJECT_REMOVED
        if (
            self._saved_scene is not None
            and scene_difference(scene, self._saved_scene) > SCENE_THRESHOLD
        ):
            return EventReason.SCENE_CHANGED
        return None

    def _remember(self, result: FrameResult, scene: Thumbnail) -> None:
        self._saved_classes = self._presence.present
        self._saved_scene = scene
        self._saved_at_s = result.frame.monotonic_s
