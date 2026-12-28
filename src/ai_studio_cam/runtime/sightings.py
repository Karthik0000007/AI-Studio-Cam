"""Tracks when each kind of object was in view, independently of snapshots.

An object that sits still for two hours causes one snapshot, but "last seen" must still
answer with the current time.
"""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

from ai_studio_cam.domain.events import PRESENT_WINDOW, Presence
from ai_studio_cam.domain.types import FrameResult, Sighting

WRITE_EVERY_S = 5.0
LONGEST_GAP_S = 10.0


@dataclass(slots=True)
class _Interval:
    first_seen: datetime
    last_seen: datetime
    written_at_s: float | None = None


class SightingTracker:
    def __init__(self, write: Callable[[Sequence[Sighting]], None]) -> None:
        self._write = write
        self._open: dict[str, _Interval] = {}
        self._last_result_s: float | None = None
        self.reset()

    def reset(self) -> None:
        """Forget everything without writing it."""
        self._presence = Presence()
        self._recent: deque[tuple[datetime, frozenset[str]]] = deque(maxlen=PRESENT_WINDOW)
        self._open.clear()
        self._last_result_s = None

    def observe(self, result: FrameResult) -> None:
        time, now_s = result.frame.captured_at, result.frame.monotonic_s
        if self._last_result_s is not None and now_s - self._last_result_s > LONGEST_GAP_S:
            # The camera was paused or lost, so nobody knows what was there in between.
            self.close()
        self._last_result_s = now_s
        classes = frozenset(found.class_name for found in result.detections)
        self._presence.update(classes)
        self._recent.append((time, classes))

        for name in self._presence.present:
            if name not in self._open:
                first = min(seen for seen, names in self._recent if name in names)
                self._open[name] = _Interval(first, first)
            if name in classes:
                interval = self._open[name]
                interval.last_seen = max(interval.last_seen, time)
        gone = self._open.keys() - self._presence.present
        due = [
            name
            for name, interval in self._open.items()
            if name in gone
            or interval.written_at_s is None
            or now_s - interval.written_at_s >= WRITE_EVERY_S
        ]
        if due:
            self._write([self._sighting(name) for name in due])
        for name in due:
            self._open[name].written_at_s = now_s
        for name in gone:
            del self._open[name]

    def saved(self, result: FrameResult) -> None:
        """Count every object in a picture that the user saved as seen.

        Otherwise the app could show this picture and still say it never saw the object.
        """
        time = result.frame.captured_at
        names = {found.class_name for found in result.detections} - self._open.keys()
        if names:
            self._write([Sighting(name, time, time, None) for name in sorted(names)])

    def close(self) -> None:
        """Write and end every interval."""
        if self._open:
            self._write([self._sighting(name) for name in self._open])
        self.reset()

    def _sighting(self, name: str) -> Sighting:
        interval = self._open[name]
        return Sighting(name, interval.first_seen, interval.last_seen, None)
