"""The running app: camera session, memory, search and preferences.

Every method may be called from any thread. Parts that fail are reported by ``statuses``,
and the others keep working.
"""

import logging
import threading
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any, Protocol

from pydantic import ValidationError

from ai_studio_cam.config import Settings, settings_error, user_zone
from ai_studio_cam.domain.errors import AiscError, CameraUnavailable, InvalidSetting
from ai_studio_cam.domain.ports import Detector, FrameSource, VectorIndex
from ai_studio_cam.domain.types import ComponentState, ComponentStatus, FrameResult, MemoryEvent
from ai_studio_cam.runtime.embedding import Embedder
from ai_studio_cam.runtime.memory_worker import MemoryWorker, Retention
from ai_studio_cam.runtime.pipeline import Pipeline
from ai_studio_cam.search.service import SearchResponse, SearchService
from ai_studio_cam.voice.asr import Language, Samples, Voice
from ai_studio_cam.voice.intents import VoiceAction, understand

logger = logging.getLogger(__name__)

# What the user can change in the app. The rest comes from the environment.
PREFERENCES = frozenset(
    {"memory_enabled", "face_masking", "retention_days", "max_storage_mb", "timezone", "locale"}
)


class PreferenceStore(Protocol):
    def saved_settings(self) -> dict[str, Any]: ...


class SessionState(StrEnum):
    STOPPED = "stopped"
    RUNNING = "running"
    PAUSED = "paused"


def with_preferences(settings: Settings, changes: Mapping[str, Any]) -> Settings:
    """Return validated settings."""
    if unknown := set(changes) - PREFERENCES:
        raise InvalidSetting(f"these cannot be changed here: {', '.join(sorted(unknown))}")
    values: dict[str, Any] = {**settings.model_dump(), **changes}
    try:
        return Settings(**values)
    except ValidationError as error:
        raise settings_error(error) from None


def load_preferences(repository: PreferenceStore, settings: Settings) -> Settings:
    """Return the settings with what the user has chosen in the app. That wins."""
    saved = repository.saved_settings()
    known = {name: value for name, value in saved.items() if name in PREFERENCES}
    try:
        return with_preferences(settings, known)
    except InvalidSetting:
        logger.warning("the saved preferences are invalid and were ignored")
        return settings


def retention_of(settings: Settings) -> Retention:
    return Retention(timedelta(days=settings.retention_days), settings.max_storage_mb * 1024 * 1024)


class Studio:
    def __init__(
        self,
        settings: Settings,
        *,
        repository: Any,
        store: Any,
        memory: MemoryWorker,
        embedder: Embedder,
        index: VectorIndex,
        voice: Voice,
        make_source: Callable[[Settings], FrameSource],
        detector: Detector,
        weak_below: float,
        now: Callable[[], datetime],
    ) -> None:
        self.repository = repository
        self.store = store
        self.memory = memory
        self.voice = voice
        self.search = SearchService(
            repository,
            index,
            embedder.encode_text,
            weak_below=weak_below,
            now=now,
            time_zone=lambda: user_zone(self.settings),
            current_view=self.view,
        )
        self._settings = settings
        self._now = now
        self._embedder = embedder
        self._pipeline = Pipeline(make_source(settings), detector, self._handle)
        self._session = SessionState.STOPPED
        # Held while the session or the preferences change, which can take seconds.
        self._changing = threading.RLock()
        self._listeners: set[Callable[[], None]] = set()
        self._listeners_lock = threading.Lock()

    # --- Life cycle ----------------------------------------------------------------------

    def start(self) -> None:
        """Open the memories. The camera stays off until ``start_session``."""
        self.voice.start()
        try:
            self.repository.open()
            # Before the worker starts, because it deletes what the preferences call old.
            self._settings = load_preferences(self.repository, self._settings)
        except AiscError as error:
            self.memory.fail(error)
            return
        self._apply(self._settings)
        self.memory.start()

    def stop(self) -> None:
        self.stop_session()
        self.voice.stop()
        self.memory.stop()
        self.repository.close()

    # --- Camera session --------------------------------------------------------------------

    @property
    def session(self) -> SessionState:
        return self._session

    def start_session(self) -> None:
        with self._changing:
            if self._session is SessionState.PAUSED:
                self._pipeline.resume()
            elif self._session is SessionState.STOPPED:
                self._pipeline.start()
            self._session = SessionState.RUNNING
        self._notify()

    def pause_session(self) -> None:
        """Turn the camera off, but keep the detector loaded."""
        with self._changing:
            if self._session is SessionState.RUNNING:
                self._session = SessionState.PAUSED
                self._pipeline.pause()
        self._notify()

    def stop_session(self) -> None:
        with self._changing:
            if self._session is not SessionState.STOPPED:
                self._session = SessionState.STOPPED
                self._pipeline.stop()
        self._notify()

    def view(self) -> FrameResult | None:
        """Return the newest result, or None if the camera is not delivering any."""
        camera, _ = self._pipeline.statuses()
        if self._session is not SessionState.RUNNING or camera.state is not ComponentState.READY:
            return None
        return self._pipeline.latest()

    def snapshot(self) -> MemoryEvent:
        view = self.view()
        if view is None:
            raise CameraUnavailable("the camera is not delivering images")
        return self.memory.snapshot(view)

    def ask_by_voice(
        self, samples: Samples, language: Language
    ) -> tuple[str, VoiceAction, SearchResponse | None]:
        """Return what was heard, what it means and, for a question, the answer."""
        text = self.voice.transcribe(samples, language)
        action = understand(text, self._now(), user_zone(self._settings))
        if action is VoiceAction.PAUSE_CAMERA:
            self.pause_session()
        return text, action, self.search.query(text) if action is VoiceAction.SEARCH else None

    def _handle(self, result: FrameResult) -> None:
        # A result can still arrive after the user has paused.
        if self._session is SessionState.RUNNING:
            self.memory.observe(result)
            self._notify()

    # --- Status ------------------------------------------------------------------------------

    @property
    def pipeline(self) -> Pipeline:
        return self._pipeline

    @property
    def is_saving(self) -> bool:
        """Whether something that appears now would be saved."""
        memory = self.memory.status()
        return (
            self._session is SessionState.RUNNING
            and self.memory.enabled
            and memory.state in (ComponentState.READY, ComponentState.DEGRADED)
            and not (memory.code or "").startswith("storage_")
        )

    def statuses(self) -> tuple[ComponentStatus, ...]:
        return (
            *self._pipeline.statuses(),
            self.memory.status(),
            self._embedder.status(),
            self.voice.status(),
        )

    def add_listener(self, listener: Callable[[], None]) -> None:
        """Call it after every result and change. It must return at once."""
        with self._listeners_lock:
            self._listeners.add(listener)

    def remove_listener(self, listener: Callable[[], None]) -> None:
        with self._listeners_lock:
            self._listeners.discard(listener)

    def _notify(self) -> None:
        with self._listeners_lock:
            listeners = list(self._listeners)
        for listener in listeners:
            listener()

    # --- Preferences ---------------------------------------------------------------------------

    @property
    def settings(self) -> Settings:
        return self._settings

    def change_settings(self, changes: Mapping[str, Any]) -> Settings:
        """Validate, save and apply. If one of these fails, nothing is changed."""
        with self._changing:
            settings = with_preferences(self._settings, changes)
            self.memory.save_settings(dict(changes))
            self._settings = settings
            self._apply(settings)
        self._notify()
        return settings

    def _apply(self, settings: Settings) -> None:
        self.memory.configure(
            enabled=settings.memory_enabled,
            masking=settings.face_masking,
            retention=retention_of(settings),
        )
