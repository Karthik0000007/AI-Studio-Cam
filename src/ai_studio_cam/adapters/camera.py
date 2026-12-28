"""Frames from a webcam or a video file, read with OpenCV."""

import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from ai_studio_cam.domain.errors import CameraDisconnected, CameraUnavailable, SourceEnded
from ai_studio_cam.domain.types import Frame, SourceInfo

if sys.platform == "win32":
    BACKENDS: tuple[int, ...] = (cv2.CAP_DSHOW, cv2.CAP_MSMF)
elif sys.platform == "linux":
    BACKENDS = (cv2.CAP_V4L2,)
else:
    BACKENDS = (cv2.CAP_ANY,)


class Capture(Protocol):
    """The part of ``cv2.VideoCapture`` that is used here."""

    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, Any]: ...
    def set(self, prop: int, value: float) -> bool: ...
    def get(self, prop: int) -> float: ...
    def release(self) -> None: ...


type OpenCapture = Callable[[int, int], Capture]


def _open_capture(index: int, backend: int) -> Capture:
    return cv2.VideoCapture(index, backend)


class _FrameCounter:
    """Numbers frames. The numbers keep increasing when a source is reopened."""

    def __init__(self) -> None:
        self._next_id = 0

    def frame(self, image: Any) -> Frame:
        self._next_id += 1
        return Frame(
            self._next_id, np.asarray(image, np.uint8), datetime.now(UTC), time.monotonic()
        )


class CameraSource:
    def __init__(
        self,
        index: int,
        width: int,
        height: int,
        *,
        backends: Sequence[int] = BACKENDS,
        open_capture: OpenCapture = _open_capture,
    ) -> None:
        self._index = index
        self._requested = (width, height)
        self._backends = backends
        self._open_capture = open_capture
        self._capture: Capture | None = None
        self._info: SourceInfo | None = None
        self._counter = _FrameCounter()

    def open(self) -> None:
        self.close()
        for backend in self._backends:
            capture = self._open_capture(self._index, backend)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._requested[0])
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._requested[1])
                # A camera used by another app can open but never deliver an image.
                ok, image = capture.read()
                if ok:
                    height, width = image.shape[:2]
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    self._info = SourceInfo(
                        f"camera:{self._index}", width, height, fps if fps > 0 else None
                    )
                    self._capture = capture
                    return
            capture.release()
        raise CameraUnavailable(f"camera {self._index} is missing or used by another app")

    def read(self) -> Frame:
        if self._capture is None:
            raise CameraDisconnected(f"camera {self._index} is not open")
        ok, image = self._capture.read()
        if not ok:
            raise CameraDisconnected(f"camera {self._index} stopped delivering images")
        return self._counter.frame(image)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def describe(self) -> SourceInfo:
        """Return the resolution the camera delivers, not the one requested."""
        if self._info is None:
            raise CameraUnavailable(f"camera {self._index} has not been opened")
        return self._info


class VideoFileSource:
    def __init__(
        self,
        path: Path,
        *,
        realtime: bool = False,
        sleep: Callable[[float], object] = time.sleep,
    ) -> None:
        self._path = path
        self._realtime = realtime
        self._sleep = sleep
        self._capture: cv2.VideoCapture | None = None
        self._info: SourceInfo | None = None
        self._counter = _FrameCounter()
        self._started_s = 0.0
        self._position = 0

    def open(self) -> None:
        self.close()
        if not self._path.is_file():
            raise CameraUnavailable(f"there is no video file at {self._path}")
        capture = cv2.VideoCapture(str(self._path))
        if not capture.isOpened():
            capture.release()
            raise CameraUnavailable(f"{self._path} is not a video that OpenCV can read")
        fps = capture.get(cv2.CAP_PROP_FPS)
        self._info = SourceInfo(
            f"file:{self._path.name}",
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps if fps > 0 else None,
        )
        self._capture = capture
        self._started_s = time.monotonic()
        self._position = 0

    def read(self) -> Frame:
        if self._capture is None or self._info is None:
            raise CameraUnavailable(f"{self._path} is not open")
        ok, image = self._capture.read()
        if not ok:
            raise SourceEnded(f"{self._path} has no more frames")
        if self._realtime and self._info.fps:
            due_s = self._started_s + self._position / self._info.fps
            if (delay := due_s - time.monotonic()) > 0:
                self._sleep(delay)
        self._position += 1
        return self._counter.frame(image)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def describe(self) -> SourceInfo:
        if self._info is None:
            raise CameraUnavailable(f"{self._path} has not been opened")
        return self._info


def make_source(source: str, width: int, height: int) -> CameraSource | VideoFileSource:
    """Create the source for a validated ``source`` setting."""
    kind, _, target = source.partition(":")
    if kind == "camera":
        return CameraSource(int(target), width, height)
    return VideoFileSource(Path(target), realtime=True)


def list_cameras(
    limit: int = 10,
    *,
    backends: Sequence[int] = BACKENDS,
    open_capture: OpenCapture = _open_capture,
) -> list[SourceInfo]:
    """Open each possible camera briefly and return those that deliver an image."""
    found = []
    for index in range(limit):
        source = CameraSource(index, 1280, 720, backends=backends, open_capture=open_capture)
        try:
            source.open()
        except CameraUnavailable:
            continue
        found.append(source.describe())
        source.close()
    return found
