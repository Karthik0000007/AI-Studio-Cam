from collections.abc import Sequence
from itertools import pairwise

import pytest
from fakes import frame_result

from ai_studio_cam.domain.types import Sighting
from ai_studio_cam.runtime.sightings import SightingTracker


class Log:
    def __init__(self) -> None:
        self.writes: list[list[Sighting]] = []

    def write(self, sightings: Sequence[Sighting]) -> None:
        self.writes.append(list(sightings))


@pytest.fixture
def log() -> Log:
    return Log()


def show(tracker: SightingTracker, classes: tuple[str, ...], start: int, count: int) -> None:
    for number in range(start, start + count):
        tracker.observe(frame_result(classes, number))


def test_interval_starts_with_the_first_detection(log: Log) -> None:
    show(SightingTracker(log.write), ("cup",), 1, 3)

    first, third = (frame_result(number=n).frame.captured_at for n in (1, 3))
    assert log.writes == [[Sighting("cup", first, third, None)]]


def test_short_detection_is_not_a_sighting(log: Log) -> None:
    tracker = SightingTracker(log.write)
    show(tracker, ("cup",), 1, 2)
    show(tracker, (), 3, 50)

    assert log.writes == []


def test_writes_are_at_most_every_five_seconds(log: Log) -> None:
    show(SightingTracker(log.write), ("cup",), 1, 200)

    times = [write[0].last_seen for write in log.writes]
    assert len(times) == 4
    assert all((b - a).total_seconds() >= 5 for a, b in pairwise(times))


def test_interval_closes_at_the_last_detection(log: Log) -> None:
    tracker = SightingTracker(log.write)
    show(tracker, ("cup",), 1, 20)
    show(tracker, (), 21, 100)

    assert log.writes[-1][0].last_seen == frame_result(number=20).frame.captured_at
    assert len(log.writes) == 2


def test_object_that_returns_gets_a_new_interval(log: Log) -> None:
    tracker = SightingTracker(log.write)
    show(tracker, ("cup",), 1, 20)
    show(tracker, (), 21, 20)
    show(tracker, ("cup",), 41, 5)

    assert log.writes[-1][0].first_seen == frame_result(number=41).frame.captured_at


def test_close_writes_the_open_intervals(log: Log) -> None:
    tracker = SightingTracker(log.write)
    show(tracker, ("cup",), 1, 20)

    tracker.close()
    tracker.close()

    assert log.writes[-1][0].last_seen == frame_result(number=20).frame.captured_at
    assert len(log.writes) == 2


def test_pause_of_the_camera_ends_the_interval(log: Log) -> None:
    tracker = SightingTracker(log.write)
    show(tracker, ("cup",), 1, 20)
    show(tracker, ("cup",), 36_000, 5)

    first_seen = [write[0].first_seen for write in log.writes]
    assert first_seen[-1] == frame_result(number=36_000).frame.captured_at
    assert log.writes[-2][0].last_seen == frame_result(number=20).frame.captured_at


def test_reset_writes_nothing(log: Log) -> None:
    tracker = SightingTracker(log.write)
    show(tracker, ("cup",), 1, 20)
    count = len(log.writes)

    tracker.reset()
    tracker.close()

    assert len(log.writes) == count
