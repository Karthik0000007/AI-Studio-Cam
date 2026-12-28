"""Camera to detections: one thread captures, another runs the detector."""

import logging
import threading
import time
from collections.abc import Callable

from ai_studio_cam.domain.errors import SourceEnded
from ai_studio_cam.domain.ports import Detector, FrameSource
from ai_studio_cam.domain.types import ComponentState, ComponentStatus, Frame, FrameResult
from ai_studio_cam.runtime.component import StatusCell, error_code
from ai_studio_cam.runtime.slot import LatestSlot

logger = logging.getLogger(__name__)

FIRST_RETRY_S = 1.0
LONGEST_RETRY_S = 10.0
MAX_ERRORS_IN_A_ROW = 10
STOP_TIMEOUT_S = 3.0
POLL_S = 0.1


class Pipeline:
    """The camera and the detector fail separately: either can work without the other."""

    def __init__(
        self,
        source: FrameSource,
        detector: Detector,
        on_result: Callable[[FrameResult], None],
        *,
        wait: Callable[[float], object] | None = None,
    ) -> None:
        self._source = source
        self._detector = detector
        self._on_result = on_result
        self._wait = wait or self._interruptible_wait
        self._camera_status = StatusCell("camera")
        self._detector_status = StatusCell("detector")
        self._slot: LatestSlot[Frame] = LatestSlot()
        self._latest: FrameResult | None = None
        self._threads: list[threading.Thread] = []
        self._detection_errors = 0
        self._inference_totals = (0, 0.0)
        # Guards the two requests below. Threads wait on it to notice them at once.
        self._requests = threading.Condition()
        self._stopping = False
        self._paused = False
        self._camera_released = threading.Event()
        self._source_ended = threading.Event()
        self._finished = threading.Event()

    @property
    def dropped_frames(self) -> int:
        return self._slot.dropped

    @property
    def detection_errors(self) -> int:
        return self._detection_errors

    @property
    def inference_totals(self) -> tuple[int, float]:
        """Return how many frames were analysed and the seconds that took."""
        return self._inference_totals

    def statuses(self) -> tuple[ComponentStatus, ComponentStatus]:
        """Return the status of the camera and of the detector."""
        return self._camera_status.get(), self._detector_status.get()

    def latest(self) -> FrameResult | None:
        return self._latest

    def start(self) -> None:
        if self._threads:
            return
        self._stopping = False
        self._paused = False
        self._slot.clear()
        for event in (self._camera_released, self._source_ended, self._finished):
            event.clear()
        self._threads = [
            threading.Thread(target=self._capture, name="capture", daemon=True),
            threading.Thread(target=self._infer, name="inference", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def pause(self) -> None:
        """Release the camera, so that its light goes off. Returns once that has happened."""
        with self._requests:
            self._paused = True
            self._requests.notify_all()
        if self._threads and not self._camera_released.wait(STOP_TIMEOUT_S):
            logger.warning("the camera did not close within %s s", STOP_TIMEOUT_S)

    def resume(self) -> None:
        with self._requests:
            self._paused = False
            self._requests.notify_all()

    def stop(self) -> None:
        with self._requests:
            self._stopping = True
            self._requests.notify_all()
        deadline = time.monotonic() + STOP_TIMEOUT_S
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        self._threads = [thread for thread in self._threads if thread.is_alive()]
        if self._threads:
            names = ", ".join(thread.name for thread in self._threads)
            logger.error("these threads did not stop in time: %s", names)

    def wait_finished(self, timeout: float) -> bool:
        """Return True once no more results will come."""
        return self._finished.wait(timeout)

    def _interruptible_wait(self, seconds: float) -> None:
        with self._requests:
            self._requests.wait_for(lambda: self._stopping or self._paused, seconds)

    def _capture(self) -> None:
        retry_s = FIRST_RETRY_S
        is_open = False
        self._camera_status.set(ComponentState.STARTING)
        try:
            while not self._stopping:
                if self._paused:
                    self._source.close()
                    is_open = False
                    self._stay_paused()
                    retry_s = FIRST_RETRY_S
                    continue
                try:
                    if not is_open:
                        self._source.open()
                        is_open = True
                    frame = self._source.read()
                except SourceEnded:
                    self._camera_status.set(ComponentState.DISABLED, SourceEnded.code)
                    return
                except Exception as error:
                    # Any camera problem can be temporary, so it is always retried.
                    self._source.close()
                    is_open = False
                    self._camera_status.set(ComponentState.DEGRADED, error_code(error), str(error))
                    self._wait(retry_s)
                    retry_s = min(retry_s * 2, LONGEST_RETRY_S)
                    continue
                retry_s = FIRST_RETRY_S
                self._camera_status.set(ComponentState.READY)
                self._slot.put(frame)
        finally:
            self._source.close()
            if self._camera_status.get().code != SourceEnded.code:
                self._camera_status.set(ComponentState.DISABLED)
            self._source_ended.set()
            self._camera_released.set()

    def _stay_paused(self) -> None:
        self._slot.clear()
        self._camera_status.set(ComponentState.DISABLED, "paused")
        self._camera_released.set()
        with self._requests:
            self._requests.wait_for(lambda: self._stopping or not self._paused)
            self._camera_released.clear()
        self._camera_status.set(ComponentState.STARTING)

    def _infer(self) -> None:
        self._detector_status.set(ComponentState.STARTING)
        try:
            self._detector.load()
            self._detector_status.set(ComponentState.READY)
            self._detect_until_done()
        except Exception as error:
            self._detector_status.set(ComponentState.FAILED, error_code(error), str(error))
        else:
            self._detector_status.set(ComponentState.DISABLED)
        finally:
            self._detector.close()
            self._finished.set()

    def _detect_until_done(self) -> None:
        errors_in_a_row = 0
        while not self._stopping:
            # Read before get(), so that a frame stored just before the end is not lost.
            no_more_frames = self._source_ended.is_set()
            frame = self._slot.get(POLL_S)
            if frame is None:
                if no_more_frames:
                    return
                continue
            start = time.perf_counter()
            try:
                detections = tuple(self._detector.detect(frame.image))
            except Exception:
                self._detection_errors += 1
                errors_in_a_row += 1
                if errors_in_a_row == MAX_ERRORS_IN_A_ROW:
                    raise
                logger.warning("detection failed for frame %s", frame.frame_id, exc_info=True)
                continue
            errors_in_a_row = 0
            elapsed_ms = (time.perf_counter() - start) * 1000
            count, seconds = self._inference_totals
            self._inference_totals = (count + 1, seconds + elapsed_ms / 1000)
            result = FrameResult(frame, detections, elapsed_ms, self._detector.id)
            self._latest = result
            try:
                self._on_result(result)
            except Exception:
                logger.exception("handling the result of frame %s failed", frame.frame_id)
