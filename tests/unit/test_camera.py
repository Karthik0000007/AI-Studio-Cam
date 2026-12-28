from collections.abc import Callable
from datetime import UTC
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_studio_cam.adapters.camera import (
    CameraSource,
    VideoFileSource,
    list_cameras,
    make_source,
)
from ai_studio_cam.domain.errors import CameraDisconnected, CameraUnavailable, SourceEnded


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    # Written with a plain name first: not every OpenCV writer accepts Japanese paths.
    plain = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(plain), cv2.VideoWriter.fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for value in range(5):
        writer.write(np.full((48, 64, 3), value * 50, np.uint8))
    writer.release()
    return plain.rename(tmp_path / "机の動画.avi")


def test_every_video_frame_is_read_once_and_in_order(clip: Path) -> None:
    source = VideoFileSource(clip)
    source.open()

    frames = [source.read() for _ in range(5)]
    with pytest.raises(SourceEnded):
        source.read()
    source.close()

    assert [round(float(frame.image.mean()) / 50) for frame in frames] == [0, 1, 2, 3, 4]
    ids = [frame.frame_id for frame in frames]
    assert ids == sorted(set(ids))
    assert all(frame.captured_at.tzinfo is UTC for frame in frames)


def test_video_describes_itself(clip: Path) -> None:
    source = VideoFileSource(clip)
    source.open()
    info = source.describe()
    source.close()

    assert (info.width, info.height, info.fps) == (64, 48, 10)


def test_realtime_video_waits_between_frames(clip: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        nonlocal now
        waits.append(seconds)
        now += seconds

    monkeypatch.setattr("time.monotonic", lambda: now)
    source = VideoFileSource(clip, realtime=True, sleep=sleep)
    source.open()
    source.read()
    source.read()
    now += 0.03  # Something else took time, so the next wait is shorter.
    source.read()
    source.close()

    assert waits == pytest.approx([0.1, 0.07])


@pytest.mark.parametrize("name", ["missing.mp4", "broken.mp4"])
def test_unreadable_video_is_unavailable(tmp_path: Path, name: str) -> None:
    (tmp_path / "broken.mp4").write_bytes(b"not a video")

    with pytest.raises(CameraUnavailable):
        VideoFileSource(tmp_path / name).open()


class FakeCapture:
    def __init__(self, frames: int, size: tuple[int, int] = (480, 640)) -> None:
        self.frames = frames
        self.size = size
        self.released = False
        self.requested: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.frames >= 0

    def set(self, prop: int, value: float) -> bool:
        self.requested[prop] = value
        return True

    def get(self, prop: int) -> float:
        return 30.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.frames <= 0:
            return False, None
        self.frames -= 1
        return True, np.zeros((*self.size, 3), np.uint8)

    def release(self) -> None:
        self.released = True


def opener(captures: list[FakeCapture]) -> Callable[[int, int], FakeCapture]:
    remaining = iter(captures)
    return lambda index, backend: next(remaining)


def test_camera_falls_back_to_the_next_backend_that_gives_a_frame() -> None:
    captures = [FakeCapture(-1), FakeCapture(0), FakeCapture(5)]
    source = CameraSource(0, 1280, 720, backends=(1, 2, 3), open_capture=opener(captures))

    source.open()

    assert [capture.released for capture in captures] == [True, True, False]
    assert captures[2].requested == {
        cv2.CAP_PROP_FRAME_WIDTH: 1280,
        cv2.CAP_PROP_FRAME_HEIGHT: 720,
    }


def test_camera_reports_the_negotiated_resolution() -> None:
    source = CameraSource(0, 1280, 720, backends=(1,), open_capture=opener([FakeCapture(5)]))
    source.open()

    assert (source.describe().width, source.describe().height) == (640, 480)


def test_camera_without_frames_is_unavailable() -> None:
    captures = [FakeCapture(0), FakeCapture(-1)]
    source = CameraSource(3, 640, 480, backends=(1, 2), open_capture=opener(captures))

    with pytest.raises(CameraUnavailable, match="camera 3"):
        source.open()
    assert all(capture.released for capture in captures)


def test_camera_that_stops_giving_frames_is_disconnected() -> None:
    source = CameraSource(0, 640, 480, backends=(1,), open_capture=opener([FakeCapture(2)]))
    source.open()
    source.read()

    with pytest.raises(CameraDisconnected):
        source.read()


def test_frame_ids_keep_increasing_after_reopening() -> None:
    captures = [FakeCapture(3), FakeCapture(3)]
    source = CameraSource(0, 640, 480, backends=(1,), open_capture=opener(captures))
    source.open()
    first = source.read()
    source.close()
    source.close()
    source.open()

    assert source.read().frame_id > first.frame_id
    assert captures[0].released


def test_only_cameras_that_give_a_frame_are_listed() -> None:
    working = {0: 5, 2: 5}

    found = list_cameras(
        limit=4,
        backends=(1,),
        open_capture=lambda index, backend: FakeCapture(working.get(index, 0)),
    )

    assert [info.name for info in found] == ["camera:0", "camera:2"]


def test_source_setting_selects_the_adapter(clip: Path) -> None:
    assert isinstance(make_source("camera:1", 640, 480), CameraSource)
    assert isinstance(make_source(f"file:{clip}", 640, 480), VideoFileSource)
