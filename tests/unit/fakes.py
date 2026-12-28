"""Stand-ins for the camera and the detector."""

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import numpy as np

from ai_studio_cam.domain.ports import Vector
from ai_studio_cam.domain.types import BBox, Detection, Frame, FrameResult, Image, SourceInfo


def wait_until(condition: Callable[[], bool], timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the expected state was not reached in time"
        time.sleep(0.002)


def detection(name: str, class_id: int = 0) -> Detection:
    return Detection(class_id, name, 0.9, BBox(1, 1, 5, 5))


class FakeSource:
    """Yields frames for ever. ``script`` maps a read number to the error to raise."""

    def __init__(
        self, script: dict[int, Exception] | None = None, interval_s: float = 0.001
    ) -> None:
        self.script = script or {}
        self.interval_s = interval_s
        self.open_errors: list[Exception] = []
        self.is_open = False
        self.reads = 0
        self.opens = 0
        self.last_id = 0

    def open(self) -> None:
        self.opens += 1
        if self.open_errors:
            raise self.open_errors.pop(0)
        self.is_open = True

    def read(self) -> Frame:
        assert self.is_open
        time.sleep(self.interval_s)
        self.reads += 1
        if error := self.script.get(self.reads):
            raise error
        self.last_id += 1
        image = np.zeros((48, 64, 3), np.uint8)
        return Frame(self.last_id, image, datetime.now(UTC), time.monotonic())

    def close(self) -> None:
        self.is_open = False

    def describe(self) -> SourceInfo:
        return SourceInfo("fake", 64, 48, None)


class FakeDetector:
    id = "fake"

    def __init__(self, detect: Callable[[Image], list[Detection]] | None = None) -> None:
        self._detect = detect or (lambda image: [detection("cup", 41)])
        self.load_error: Exception | None = None
        self.calls = 0
        self.closed = threading.Event()

    def load(self) -> None:
        if self.load_error:
            raise self.load_error

    def detect(self, image: Image) -> list[Detection]:
        self.calls += 1
        return self._detect(image)

    def close(self) -> None:
        self.closed.set()


class FakeMasker:
    """Masks nothing, but reports one face for every image."""

    def __init__(self) -> None:
        self.load_error: Exception | None = None
        self.mask_error: Exception | None = None

    def load(self) -> None:
        if self.load_error:
            raise self.load_error

    def mask(self, image: Image) -> tuple[Image, int]:
        if self.mask_error:
            raise self.mask_error
        masked = image.copy()
        masked[:] = 255
        return masked, 1


class FakeEncoder:
    """Two dimensions: how dark and how bright. The text "bright" matches white images."""

    id = "fake"
    dim = 2

    def __init__(self) -> None:
        self.load_error: Exception | None = None
        self.before_image: Callable[[], None] = lambda: None
        self.images = 0

    def load(self) -> None:
        if self.load_error:
            raise self.load_error

    def encode_image(self, image: Image) -> Vector:
        self.images += 1
        self.before_image()
        return self._unit(float(image.mean()) / 255)

    def encode_text(self, text: str) -> Vector:
        return self._unit(1.0 if "bright" in text else 0.0)

    @staticmethod
    def _unit(brightness: float) -> Vector:
        vector = np.array([1 - brightness, brightness], np.float32)
        return np.asarray(vector / np.linalg.norm(vector), np.float32)


def frame_result(
    classes: tuple[str, ...] = ("cup",), number: int = 1, seconds: float | None = None
) -> FrameResult:
    """A result at a simulated time, by default one tenth of a second per number."""
    seconds = number * 0.1 if seconds is None else seconds
    captured_at = datetime(2027, 1, 15, tzinfo=UTC) + timedelta(seconds=seconds)
    frame = Frame(number, np.full((48, 64, 3), 100, np.uint8), captured_at, seconds)
    return FrameResult(frame, tuple(detection(name) for name in classes), 1.0, "fake")
