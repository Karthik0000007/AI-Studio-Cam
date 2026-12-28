from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from fakes import detection

from ai_studio_cam.domain.events import EventSelector, scene_difference, thumbnail
from ai_studio_cam.domain.types import EventReason, Frame, FrameResult

START = datetime(2027, 1, 15, tzinfo=UTC)
INTERVAL_S = 0.1
CUP = ("cup",)
NOTHING: tuple[str, ...] = ()


class Scene:
    """Feeds results to a selector at ten per second of simulated time."""

    def __init__(self, cooldown_s: float = 5) -> None:
        self.selector = EventSelector(cooldown_s)
        self.number = 0

    def result(self, classes: Sequence[str], brightness: int = 100) -> FrameResult:
        self.number += 1
        seconds = self.number * INTERVAL_S
        image = np.full((72, 128, 3), brightness, np.uint8)
        frame = Frame(self.number, image, START + timedelta(seconds=seconds), seconds)
        return FrameResult(frame, tuple(detection(name) for name in classes), 1.0, "fake")

    def show(
        self, results: Iterable[Sequence[str]], brightness: int = 100
    ) -> list[tuple[int, EventReason]]:
        """Return the number of each result that caused an event, with the reason."""
        events = []
        for classes in results:
            result = self.result(classes, brightness)
            if reason := self.selector.observe(result):
                events.append((result.frame.frame_id, reason))
        return events


def test_static_scene_gives_exactly_one_event() -> None:
    assert Scene().show([("cup", "laptop")] * 1000) == [(3, EventReason.OBJECT_APPEARED)]


def test_static_empty_scene_gives_no_event() -> None:
    assert Scene().show([NOTHING] * 1000) == []


def test_object_flickering_every_other_frame_gives_at_most_one_event() -> None:
    assert len(Scene().show([CUP, NOTHING] * 500)) <= 1


def test_object_seen_in_two_of_five_results_is_not_present() -> None:
    assert Scene().show([CUP, NOTHING, NOTHING, CUP, NOTHING] * 100) == []


def test_removed_object_gives_an_event_after_ten_results_without_it() -> None:
    scene = Scene(cooldown_s=0)
    scene.show([CUP] * 20)

    assert scene.show([NOTHING] * 100) == [(30, EventReason.OBJECT_REMOVED)]


def test_object_missing_for_nine_results_is_not_removed() -> None:
    scene = Scene(cooldown_s=0)
    scene.show([CUP] * 20)

    assert scene.show(([NOTHING] * 9 + [CUP]) * 20) == []


def test_second_object_gives_a_new_event() -> None:
    scene = Scene(cooldown_s=0)
    scene.show([CUP] * 20)

    assert scene.show([("cup", "book")] * 50) == [(23, EventReason.OBJECT_APPEARED)]


def test_change_during_the_cooldown_is_saved_once_when_it_ends() -> None:
    scene = Scene(cooldown_s=5)
    assert scene.show([CUP] * 10) == [(3, EventReason.OBJECT_APPEARED)]

    events = scene.show([("cup", "book")] * 200)

    assert events == [(53, EventReason.OBJECT_APPEARED)]


def test_change_that_is_undone_during_the_cooldown_is_not_saved() -> None:
    scene = Scene(cooldown_s=5)
    scene.show([CUP] * 10)
    scene.show([("cup", "book")] * 10)

    assert scene.show([CUP] * 200) == []


def test_large_brightness_change_gives_a_scene_event() -> None:
    scene = Scene(cooldown_s=0)
    scene.show([NOTHING] * 5, brightness=100)

    # 0.12 of the range is 30.6 levels.
    assert scene.show([NOTHING] * 20, brightness=130) == []
    assert scene.show([NOTHING] * 20, brightness=131) == [(26, EventReason.SCENE_CHANGED)]


def test_manual_snapshot_ignores_the_cooldown_and_is_always_accepted() -> None:
    scene = Scene(cooldown_s=5)
    scene.show([CUP] * 5)

    reasons = [scene.selector.manual(scene.result(CUP)) for _ in range(3)]

    assert reasons == [EventReason.MANUAL] * 3


def test_manual_snapshot_already_contains_the_change() -> None:
    scene = Scene(cooldown_s=5)
    scene.show([CUP] * 10)
    scene.show([("cup", "book")] * 10)

    scene.selector.manual(scene.result(("cup", "book")))

    assert scene.show([("cup", "book")] * 200) == []


def test_reset_forgets_the_scene() -> None:
    scene = Scene(cooldown_s=5)
    scene.show([CUP] * 10)

    scene.selector.reset()

    assert len(scene.show([CUP] * 10)) == 1


@pytest.mark.parametrize("size", [(720, 1280), (48, 64), (20, 30), (1, 1)])
def test_thumbnail_works_for_every_image_size(size: tuple[int, int]) -> None:
    white = thumbnail(np.full((*size, 3), 255, np.uint8))

    assert white.shape == (36, 64)
    assert white.min() == pytest.approx(1)
    assert scene_difference(white, thumbnail(np.zeros((*size, 3), np.uint8))) == pytest.approx(1)


def test_camera_noise_is_not_a_scene_change() -> None:
    noise = np.random.default_rng(0)
    first, second = (
        thumbnail(noise.normal(128, 25, (720, 1280, 3)).clip(0, 255).astype(np.uint8))
        for _ in range(2)
    )

    assert scene_difference(first, second) < 0.02
