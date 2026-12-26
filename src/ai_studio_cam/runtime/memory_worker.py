"""Saves memories in one thread, which is the only one that writes to the database."""

import logging
import queue
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from datetime import datetime
from typing import Protocol

from ai_studio_cam.domain.errors import (
    AiscError,
    FaceMaskingUnavailable,
    MemoryBusy,
    MemoryDisabled,
)
from ai_studio_cam.domain.events import EventSelector
from ai_studio_cam.domain.ports import FaceMasker
from ai_studio_cam.domain.types import (
    ComponentState,
    Detection,
    EventReason,
    FrameResult,
    Image,
    MemoryEvent,
)
from ai_studio_cam.runtime.component import Component, error_code

logger = logging.getLogger(__name__)

PERSON = "person"
ANSWER_TIMEOUT_S = 30.0
type Task = Callable[[], None]


class Repository(Protocol):
    """The part of the event repository that the worker uses."""

    def open(self) -> None: ...
    def close(self) -> None: ...
    def reconcile(self) -> object: ...
    def add(
        self,
        image: Image,
        *,
        captured_at: datetime,
        reason: EventReason,
        faces_masked: int,
        detector_id: str,
        detections: Sequence[Detection],
    ) -> MemoryEvent: ...


class MemoryWorker(Component):
    def __init__(
        self,
        repository: Repository,
        masker: FaceMasker,
        selector: EventSelector,
        *,
        enabled: bool = True,
        masking: bool = True,
        maxsize: int = 32,
    ) -> None:
        super().__init__("memory")
        self._repository = repository
        self._masker = masker
        self._masker_loaded = False
        self._masking = masking
        self._selector = selector
        self._enabled = enabled
        # Guards the selector, which the inference thread and snapshot() both use.
        self._lock = threading.Lock()
        self._tasks: queue.Queue[Task | None] = queue.Queue(maxsize)
        self._thread: threading.Thread | None = None
        self._dropped_events = 0
        # Current problems by kind. Only the memory thread changes them.
        self._problems: dict[str, AiscError] = {}

    @property
    def dropped_events(self) -> int:
        return self._dropped_events

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = enabled
            self._selector.reset()

    def observe(self, result: FrameResult) -> None:
        """Save the result if something changed. Called for every result, never blocks."""
        with self._lock:
            if not self._enabled or self._thread is None:
                return
            reason = self._selector.observe(result)
            if reason is not None:
                try:
                    self._tasks.put_nowait(lambda: self._save_automatically(result, reason))
                except queue.Full:
                    self._dropped_events += 1
                    logger.warning("too many events are waiting, so one was dropped")

    def snapshot(self, result: FrameResult) -> MemoryEvent:
        """Save this result now and wait for it. Raises if that is not possible."""
        answer: Future[MemoryEvent] = Future()
        with self._lock:
            if not self._enabled or self._thread is None:
                raise MemoryDisabled("saving memories is turned off")
            try:
                self._tasks.put_nowait(
                    lambda: _answer(answer, lambda: self._save(result, EventReason.MANUAL))
                )
            except queue.Full:
                raise MemoryBusy("too many events are waiting to be saved") from None
            self._selector.manual(result)
        return self._wait(answer)

    def on_start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="memory", daemon=True)
        self._thread.start()
        try:
            self._call(self._prepare)
        except Exception:
            self._end_thread()
            raise

    def on_stop(self) -> None:
        self._end_thread()

    def _end_thread(self) -> None:
        with self._lock:
            thread, self._thread = self._thread, None
        if thread is None:
            return
        self._tasks.put(None)
        thread.join(ANSWER_TIMEOUT_S)
        if thread.is_alive():
            logger.error("the memory thread did not stop in time")
            return
        self._repository.close()

    def _call[T](self, action: Callable[[], T]) -> T:
        """Run an action in the memory thread and return its result."""
        answer: Future[T] = Future()
        try:
            self._tasks.put(lambda: _answer(answer, action), timeout=ANSWER_TIMEOUT_S)
        except queue.Full:
            raise MemoryBusy("the memory thread is not responding") from None
        return self._wait(answer)

    @staticmethod
    def _wait[T](answer: Future[T]) -> T:
        try:
            return answer.result(ANSWER_TIMEOUT_S)
        except TimeoutError:
            raise MemoryBusy("the memory thread is not responding") from None

    def _run(self) -> None:
        while (task := self._tasks.get()) is not None:
            task()

    def _prepare(self) -> None:
        self._repository.open()
        self._repository.reconcile()
        if self._masking:
            self._load_masker()

    def _save_automatically(self, result: FrameResult, reason: EventReason) -> None:
        try:
            self._save(result, reason)
        except AiscError as error:
            logger.warning("an event was not saved (%s): %s", error.code, error)
        except Exception:
            logger.exception("an event was not saved")

    def _save(self, result: FrameResult, reason: EventReason) -> MemoryEvent:
        image, faces = self._mask(result)
        try:
            event = self._repository.add(
                image,
                captured_at=result.frame.captured_at,
                reason=reason,
                faces_masked=faces,
                detector_id=result.detector_id,
                detections=result.detections,
            )
        except Exception as error:
            problem = error if isinstance(error, AiscError) else AiscError(str(error))
            self._report("storage", problem)
            raise
        self._report("storage", None)
        logger.info("saved memory %s (%s)", event.id, reason.value)
        return event

    def _mask(self, result: FrameResult) -> tuple[Image, int]:
        """Mask faces. Without a working face model, refuse images that show a person."""
        if not self._masking:
            return result.frame.image, 0
        if self._masker_loaded or self._load_masker():
            try:
                masked = self._masker.mask(result.frame.image)
            except Exception as error:
                logger.exception("face masking failed")
                self._report("masking", FaceMaskingUnavailable(str(error)))
            else:
                self._report("masking", None)
                return masked
        if any(found.class_name == PERSON for found in result.detections):
            raise FaceMaskingUnavailable("an image with a person was not saved")
        return result.frame.image, 0

    def _load_masker(self) -> bool:
        try:
            self._masker.load()
        except Exception as error:
            detail = f"images with a person are not saved ({error_code(error)}: {error})"
            self._report("masking", FaceMaskingUnavailable(detail))
            return False
        self._masker_loaded = True
        self._report("masking", None)
        return True

    def _report(self, kind: str, problem: AiscError | None) -> None:
        if problem is None:
            self._problems.pop(kind, None)
        else:
            self._problems[kind] = problem
        current = self._problems.get("storage") or self._problems.get("masking")
        if current is None:
            self.set_status(ComponentState.READY)
        else:
            self.set_status(ComponentState.DEGRADED, current.code, str(current))


def _answer[T](answer: Future[T], action: Callable[[], T]) -> None:
    try:
        answer.set_result(action())
    except Exception as error:
        answer.set_exception(error)
