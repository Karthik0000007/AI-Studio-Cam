"""Wakes a waiting coroutine when a thread of the app has something new."""

import asyncio
from types import TracebackType
from typing import Self

from ai_studio_cam.runtime.studio import Studio

# Some changes, such as a camera that is lost, are only noticed by looking.
LONGEST_WAIT_S = 0.5


class Changes:
    def __init__(self, studio: Studio) -> None:
        self._studio = studio
        self._loop = asyncio.get_running_loop()
        self._changed = asyncio.Event()

    def __enter__(self) -> Self:
        self._studio.add_listener(self._notify)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._studio.remove_listener(self._notify)

    def _notify(self) -> None:
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._changed.set)

    async def wait(self) -> None:
        try:
            await asyncio.wait_for(self._changed.wait(), LONGEST_WAIT_S)
        except TimeoutError:
            pass
        self._changed.clear()
