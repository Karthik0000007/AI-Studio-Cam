"""Saves memories in one thread, which is the only one that writes to the database."""

import logging
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from ai_studio_cam.domain.errors import (
    AiscError,
    FaceMaskingUnavailable,
    MemoryBusy,
    MemoryDisabled,
    StorageUnavailable,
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
    Sighting,
)
from ai_studio_cam.runtime.component import Component, error_code
from ai_studio_cam.runtime.embedding import Embedder
from ai_studio_cam.runtime.sightings import SightingTracker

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
    def save_sightings(self, sightings: Sequence[Sighting]) -> None: ...
    def delete_event(self, event_id: str) -> None: ...
    def delete_all(self) -> None: ...
    def save_settings(self, settings: Mapping[str, Any]) -> None: ...
    def apply_retention(self, now: datetime, *, max_age: timedelta, max_bytes: int) -> int: ...


@dataclass(frozen=True, slots=True)
class Retention:
    max_age: timedelta
    max_bytes: int


class MemoryWorker(Component):
    def __init__(
        self,
        repository: Repository,
        masker: FaceMasker,
        selector: EventSelector,
        *,
        enabled: bool = True,
        masking: bool = True,
        retention: Retention | None = None,
        retention_every_s: float = 3600,
        embedder: Embedder | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        maxsize: int = 32,
    ) -> None:
        super().__init__("memory")
        self._repository = repository
        self._masker = masker
        self._masker_loaded = False
        self._masking = masking
        self._selector = selector
        self._enabled = enabled
        self._tracker = SightingTracker(self._queue_sightings)
        self._retention = retention
        self._retention_every_s = retention_every_s
        self._next_retention_s: float | None = None
        self._embedder = embedder
        self._next_embedding_s: float | None = None
        self._now = now
        # Guards the selector and the tracker, which several threads use.
        self._lock = threading.Lock()
        # Only events are limited: each holds an image. Everything else is small and rare.
        self._tasks: queue.Queue[Task | None] = queue.Queue()
        self._free_event_slots = threading.Semaphore(maxsize)
        self._waiting_sightings: dict[tuple[str, datetime], Sighting] = {}
        self._thread: threading.Thread | None = None
        self._dropped_events = 0
        # Current problems by kind. Only the memory thread changes them.
        self._problems: dict[str, AiscError] = {}
        # Why there is no memory thread, so that every request can say it.
        self._failure: AiscError | None = None

    @property
    def dropped_events(self) -> int:
        return self._dropped_events

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if self._enabled and not enabled:
                self._tracker.close()
            self._enabled = enabled
            self._selector.reset()

    def configure(self, *, enabled: bool, masking: bool, retention: Retention) -> None:
        """Change the preferences, before or after starting."""

        def apply() -> None:
            self._masking = masking
            if masking and not self._masker_loaded:
                self._load_masker()
            elif not masking:
                self._report("masking", None)
            if retention != self._retention:
                self._retention = retention
                self._apply_retention()

        if self._thread is None:
            self._masking, self._retention = masking, retention
        else:
            self._call(apply)
        if enabled != self._enabled:
            self.set_enabled(enabled)

    def save_settings(self, settings: Mapping[str, Any]) -> None:
        self._call(lambda: self._repository.save_settings(settings))

    def observe(self, result: FrameResult) -> None:
        """Save the result if something changed. Called for every result, never blocks."""
        with self._lock:
            if not self._enabled or self._thread is None:
                return
            # First, so that the sighting exists when the event is linked to it.
            self._tracker.observe(result)
            reason = self._selector.observe(result)
            if reason is not None:
                if not self._queue_event(lambda: self._save_automatically(result, reason)):
                    self._dropped_events += 1
                    logger.warning("too many events are waiting, so one was dropped")

    def snapshot(self, result: FrameResult) -> MemoryEvent:
        """Save this result now and wait for it. Raises if that is not possible."""
        answer: Future[MemoryEvent] = Future()
        with self._lock:
            if self._failure is not None:
                raise self._failure
            if not self._enabled or self._thread is None:
                raise MemoryDisabled("saving memories is turned off")
            # First, so that the sighting exists when the event is linked to it.
            self._tracker.saved(result)
            if not self._queue_event(
                lambda: _answer(answer, lambda: self._save(result, EventReason.MANUAL))
            ):
                raise MemoryBusy("too many events are waiting to be saved")
            self._selector.manual(result)
        return self._wait(answer)

    def delete_event(self, event_id: str) -> None:
        def delete() -> None:
            self._repository.delete_event(event_id)
            self._forget_deleted()

        self._call(delete)

    def delete_all(self) -> None:
        with self._lock:
            # Otherwise the next write would bring back when an object was first seen.
            self._tracker.reset()
            self._waiting_sightings.clear()
            self._selector.reset()

        def delete() -> None:
            self._repository.delete_all()
            self._forget_deleted()

        self._call(delete)

    def fail(self, error: AiscError) -> None:
        """Do not start, because the memories cannot be opened."""
        self._failure = error
        self.set_status(ComponentState.FAILED, error.code, str(error))

    def wait_until_saved(self) -> None:
        """Return once everything queued so far has been handled."""
        self._call(lambda: None)

    def on_start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="memory", daemon=True)
        self._thread.start()
        try:
            self._call(self._prepare)
        except Exception as error:
            self._failure = error if isinstance(error, AiscError) else None
            self._end_thread()
            raise

    def on_stop(self) -> None:
        self._end_thread()

    def _end_thread(self) -> None:
        with self._lock:
            if self._thread is None:
                return
            self._tracker.close()
            thread, self._thread = self._thread, None
        self._tasks.put(None)
        thread.join(ANSWER_TIMEOUT_S)
        if thread.is_alive():
            logger.error("the memory thread did not stop in time")
            return
        self._repository.close()
        if self._embedder is not None:
            self._embedder.close()

    def _queue_event(self, task: Task) -> bool:
        """Queue a task that holds an image. Return False if too many are waiting."""
        if not self._free_event_slots.acquire(blocking=False):
            return False

        def run() -> None:
            self._free_event_slots.release()
            task()

        self._tasks.put(run)
        return True

    def _call[T](self, action: Callable[[], T]) -> T:
        """Run an action in the memory thread and return its result."""
        if self._thread is None:
            raise self._failure or StorageUnavailable("the memory thread is not running")
        answer: Future[T] = Future()
        self._tasks.put(lambda: _answer(answer, action))
        return self._wait(answer)

    @staticmethod
    def _wait[T](answer: Future[T]) -> T:
        try:
            return answer.result(ANSWER_TIMEOUT_S)
        except TimeoutError:
            raise MemoryBusy("the memory thread is not responding") from None

    def _run(self) -> None:
        while True:
            now = time.monotonic()
            if self._next_retention_s is not None and self._next_retention_s <= now:
                self._apply_retention()
                continue
            times = [
                at for at in (self._next_retention_s, self._next_embedding_s) if at is not None
            ]
            timeout = max(0.0, min(times) - now) if times else None
            try:
                task = self._tasks.get(timeout=timeout)
            except queue.Empty:
                self._embed()
                continue
            if task is None:
                self._next_retention_s = self._next_embedding_s = None
                return
            task()
            # The task may have saved a memory that needs a vector.
            self._embed_soon()

    def _embed(self) -> None:
        """Encode one memory if it is time to. Called only when no task is waiting."""
        if self._embedder is None or self._next_embedding_s is None:
            return
        if self._next_embedding_s <= time.monotonic():
            pause = self._embedder.step()
            self._next_embedding_s = None if pause is None else time.monotonic() + pause

    def _embed_soon(self) -> None:
        if self._embedder is not None:
            self._next_embedding_s = time.monotonic()

    def _forget_deleted(self) -> None:
        if self._embedder is not None:
            self._embedder.forget_deleted()

    def _prepare(self) -> None:
        self._repository.open()
        self._repository.reconcile()
        if self._embedder is not None:
            self._embedder.prepare()
        self._apply_retention()
        if self._masking:
            self._load_masker()

    def _apply_retention(self) -> None:
        if self._retention is None:
            return
        self._next_retention_s = time.monotonic() + self._retention_every_s
        try:
            removed = self._repository.apply_retention(
                self._now(),
                max_age=self._retention.max_age,
                max_bytes=self._retention.max_bytes,
            )
        except Exception:
            logger.exception("old memories could not be removed")
        else:
            if removed:
                self._forget_deleted()
                logger.info("removed %s old memories", removed)

    def _queue_sightings(self, sightings: Sequence[Sighting]) -> None:
        """Called with the lock held. Newer versions of a sighting replace waiting ones."""
        is_queued = bool(self._waiting_sightings)
        self._waiting_sightings.update(
            {(seen.class_name, seen.first_seen): seen for seen in sightings}
        )
        if not is_queued:
            self._tasks.put(self._save_sightings)

    def _save_sightings(self) -> None:
        with self._lock:
            sightings = list(self._waiting_sightings.values())
            self._waiting_sightings.clear()
        try:
            self._repository.save_sightings(sightings)
        except Exception:
            logger.exception("sightings were not saved")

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
