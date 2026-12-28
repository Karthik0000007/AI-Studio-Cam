import threading
import time
from collections.abc import Callable, Iterator

import pytest
from fakes import FakeDetector, FakeSource, detection, wait_until

from ai_studio_cam.domain.errors import (
    CameraDisconnected,
    CameraUnavailable,
    ModelMissing,
    SourceEnded,
)
from ai_studio_cam.domain.types import ComponentState, Detection, FrameResult, Image
from ai_studio_cam.runtime.pipeline import Pipeline

type MakePipeline = Callable[..., Pipeline]


@pytest.fixture
def make() -> Iterator[MakePipeline]:
    pipelines: list[Pipeline] = []

    def build(
        source: FakeSource,
        detector: FakeDetector | None = None,
        on_result: Callable[[FrameResult], None] = lambda result: None,
        **options: object,
    ) -> Pipeline:
        pipeline = Pipeline(source, detector or FakeDetector(), on_result, **options)  # type: ignore[arg-type]
        pipelines.append(pipeline)
        return pipeline

    yield build
    for pipeline in pipelines:
        pipeline.stop()


def states(pipeline: Pipeline) -> tuple[str, str]:
    camera, detector = pipeline.statuses()
    return camera.state.value, detector.state.value


def test_results_reach_the_callback_and_latest(make: MakePipeline) -> None:
    results: list[FrameResult] = []
    pipeline = make(FakeSource(), on_result=results.append)
    assert pipeline.latest() is None

    pipeline.start()
    wait_until(lambda: len(results) >= 3)

    assert states(pipeline) == ("ready", "ready")
    assert results[0].detections == (detection("cup", 41),)
    assert results[0].detector_id == "fake"
    assert results[0].inference_ms >= 0
    latest = pipeline.latest()
    assert latest is not None
    assert latest.frame.frame_id >= results[2].frame.frame_id


def test_slow_detector_always_starts_on_a_frame_at_most_two_behind(make: MakePipeline) -> None:
    source = FakeSource(interval_s=0.003)
    behind: list[int] = []
    started_at = 0

    def slow(image: Image) -> list[Detection]:
        nonlocal started_at
        started_at = source.last_id
        time.sleep(0.03)
        return []

    pipeline = make(
        source, FakeDetector(slow), lambda r: behind.append(started_at - r.frame.frame_id)
    )
    pipeline.start()
    wait_until(lambda: len(behind) >= 10)

    assert max(behind) <= 2
    assert pipeline.dropped_frames > 20


def test_lost_camera_is_degraded_and_recovers(make: MakePipeline) -> None:
    source = FakeSource({3: CameraDisconnected("unplugged")})
    seen: list[tuple[str, str | None]] = []
    results: list[FrameResult] = []

    def wait(seconds: float) -> None:
        camera = pipeline.statuses()[0]
        seen.append((camera.state.value, camera.code))

    pipeline = make(source, on_result=results.append, wait=wait)
    pipeline.start()
    wait_until(lambda: source.last_id > 5)

    assert seen == [("degraded", "camera_disconnected")]
    assert pipeline.statuses()[0].state is ComponentState.READY
    assert source.opens == 2


def test_retry_waits_grow_to_ten_seconds_and_start_again_after_a_frame(
    make: MakePipeline,
) -> None:
    source = FakeSource({1: CameraDisconnected("again")})
    source.open_errors = [CameraUnavailable("busy") for _ in range(6)]
    waits: list[float] = []

    pipeline = make(source, wait=waits.append)
    pipeline.start()
    wait_until(lambda: source.last_id >= 2)
    source.script[source.reads + 5] = CameraDisconnected("later")
    count = len(waits)
    wait_until(lambda: len(waits) > count)

    assert waits[:7] == [1, 2, 4, 8, 10, 10, 10]
    assert waits[7] == 1


def test_unexpected_camera_error_is_retried(make: MakePipeline) -> None:
    source = FakeSource({2: RuntimeError("driver bug")})
    codes: list[str | None] = []
    pipeline = make(source, wait=lambda s: codes.append(pipeline.statuses()[0].code))

    pipeline.start()
    wait_until(lambda: source.last_id > 3)

    assert codes == ["internal_error"]


def test_one_detection_error_is_counted_and_skipped(make: MakePipeline) -> None:
    calls = 0

    def flaky(image: Image) -> list[Detection]:
        nonlocal calls
        calls += 1
        if calls % 10 != 0:
            raise RuntimeError("bad frame")
        return []

    results: list[FrameResult] = []
    pipeline = make(FakeSource(), FakeDetector(flaky), results.append)
    pipeline.start()
    wait_until(lambda: len(results) >= 2)

    assert pipeline.detection_errors >= 18
    assert states(pipeline) == ("ready", "ready")


def test_ten_detection_errors_in_a_row_fail_but_keep_the_camera(make: MakePipeline) -> None:
    def broken(image: Image) -> list[Detection]:
        raise RuntimeError("broken")

    detector = FakeDetector(broken)
    pipeline = make(FakeSource(), detector)
    pipeline.start()
    wait_until(lambda: states(pipeline)[1] == "failed")

    assert detector.calls == 10
    assert states(pipeline)[0] == "ready"
    assert detector.closed.wait(1)


def test_missing_model_fails_the_detector_only(make: MakePipeline) -> None:
    detector = FakeDetector()
    detector.load_error = ModelMissing("run fetch")
    pipeline = make(FakeSource(), detector)

    pipeline.start()
    wait_until(lambda: states(pipeline) == ("ready", "failed"))

    assert pipeline.statuses()[1].code == "model_missing"


def test_an_error_in_the_callback_does_not_stop_detection(make: MakePipeline) -> None:
    calls: list[int] = []

    def callback(result: FrameResult) -> None:
        calls.append(result.frame.frame_id)
        raise RuntimeError("listener bug")

    pipeline = make(FakeSource(), on_result=callback)
    pipeline.start()
    wait_until(lambda: len(calls) >= 3)

    assert states(pipeline) == ("ready", "ready")


def test_pause_releases_the_camera_and_resume_reopens_it(make: MakePipeline) -> None:
    source = FakeSource()
    pipeline = make(source)
    pipeline.start()
    wait_until(lambda: source.last_id > 2)

    pipeline.pause()

    assert not source.is_open
    camera = pipeline.statuses()[0]
    assert (camera.state, camera.code) == (ComponentState.DISABLED, "paused")
    reads = source.reads
    time.sleep(0.02)
    assert source.reads == reads

    pipeline.resume()
    wait_until(lambda: source.reads > reads)
    assert source.is_open


def test_pause_interrupts_a_retry_wait(make: MakePipeline) -> None:
    source = FakeSource()
    source.open_errors = [CameraUnavailable("busy")] * 50
    pipeline = make(source)
    pipeline.start()
    wait_until(lambda: source.opens == 1)

    start = time.monotonic()
    pipeline.pause()

    assert time.monotonic() - start < 0.5
    assert pipeline.statuses()[0].code == "paused"


def test_stop_joins_every_thread_quickly(make: MakePipeline) -> None:
    before = set(threading.enumerate())
    source, detector = FakeSource(), FakeDetector()
    pipeline = make(source, detector)
    pipeline.start()
    wait_until(lambda: detector.calls > 2)

    start = time.monotonic()
    pipeline.stop()
    pipeline.stop()

    assert time.monotonic() - start < 3
    assert set(threading.enumerate()) <= before
    assert not source.is_open
    assert detector.closed.is_set()
    assert states(pipeline) == ("disabled", "disabled")


def test_stop_works_while_paused_and_while_retrying(make: MakePipeline) -> None:
    paused = make(FakeSource())
    paused.start()
    paused.pause()
    retrying_source = FakeSource()
    retrying_source.open_errors = [CameraUnavailable("busy")] * 50
    retrying = make(retrying_source)
    retrying.start()
    wait_until(lambda: retrying_source.opens == 1)

    start = time.monotonic()
    paused.stop()
    retrying.stop()

    assert time.monotonic() - start < 1


def test_can_start_again_after_stop(make: MakePipeline) -> None:
    source = FakeSource()
    pipeline = make(source)
    pipeline.start()
    wait_until(lambda: source.last_id > 1)
    pipeline.stop()
    last = source.last_id

    pipeline.start()

    wait_until(lambda: source.last_id > last + 1)


def test_last_frame_is_processed_when_the_source_ends(make: MakePipeline) -> None:
    results: list[int] = []
    pipeline = make(
        FakeSource({4: SourceEnded("end")}), on_result=lambda r: results.append(r.frame.frame_id)
    )
    pipeline.start()

    assert pipeline.wait_finished(5)
    assert results[-1] == 3
    camera = pipeline.statuses()[0]
    assert (camera.state, camera.code) == (ComponentState.DISABLED, "source_ended")


def test_pause_after_the_source_ended_returns_at_once(make: MakePipeline) -> None:
    pipeline = make(FakeSource({1: SourceEnded("end")}))
    pipeline.start()
    assert pipeline.wait_finished(5)

    start = time.monotonic()
    pipeline.pause()

    assert time.monotonic() - start < 0.5


def test_starting_after_a_paused_stop_is_not_paused(make: MakePipeline) -> None:
    source = FakeSource()
    pipeline = make(source)
    pipeline.start()
    pipeline.pause()
    pipeline.stop()
    last = source.last_id

    pipeline.start()

    wait_until(lambda: source.last_id > last)
