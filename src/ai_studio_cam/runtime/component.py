"""A part of the app that can fail without taking the others down."""

import logging
import threading
from datetime import UTC, datetime

from ai_studio_cam.domain.errors import AiscError
from ai_studio_cam.domain.types import ComponentState, ComponentStatus

logger = logging.getLogger(__name__)


def error_code(error: Exception) -> str:
    return error.code if isinstance(error, AiscError) else AiscError.code


class StatusCell:
    """A status that one thread writes and others read."""

    def __init__(self, name: str) -> None:
        self._lock = threading.Lock()
        self._status = ComponentStatus(name, ComponentState.DISABLED, None, None, datetime.now(UTC))

    def get(self) -> ComponentStatus:
        with self._lock:
            return self._status

    def set(
        self, state: ComponentState, code: str | None = None, detail: str | None = None
    ) -> None:
        with self._lock:
            old = self._status
            if (old.state, old.code, old.detail) == (state, code, detail):
                return
            self._status = ComponentStatus(old.name, state, code, detail, datetime.now(UTC))
        logger.info("%s is %s%s", old.name, state.value, f" ({code})" if code else "")


class Component:
    """Subclasses implement ``on_start`` and ``on_stop``."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._status = StatusCell(name)
        self._started = False

    def on_start(self) -> None: ...

    def on_stop(self) -> None: ...

    def start(self) -> None:
        """Start, or end as ``failed``. This never raises."""
        if self._started:
            return
        self._started = True
        self._status.set(ComponentState.STARTING)
        try:
            self.on_start()
        except Exception as error:
            if not isinstance(error, AiscError):
                logger.exception("%s could not start", self.name)
            self._status.set(ComponentState.FAILED, error_code(error), str(error))
            return
        if self.status().state is ComponentState.STARTING:
            self._status.set(ComponentState.READY)

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        try:
            self.on_stop()
        except Exception:
            logger.exception("%s did not stop cleanly", self.name)
        self._status.set(ComponentState.DISABLED)

    def status(self) -> ComponentStatus:
        return self._status.get()

    def set_status(
        self, state: ComponentState, code: str | None = None, detail: str | None = None
    ) -> None:
        self._status.set(state, code, detail)


class ComponentRegistry:
    def __init__(self) -> None:
        self._components: list[Component] = []

    def register(self, component: Component) -> None:
        self._components.append(component)

    def start_all(self) -> None:
        for component in self._components:
            component.start()

    def stop_all(self) -> None:
        for component in reversed(self._components):
            component.stop()

    def statuses(self) -> tuple[ComponentStatus, ...]:
        return tuple(component.status() for component in self._components)
