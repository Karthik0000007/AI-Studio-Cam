"""Events in SQLite, which is the source of truth.

A row always has an image file: files are written before rows and deleted after them.
A file without a row is a leftover, and ``reconcile`` removes it.

Only the memory thread writes. Other threads may read, each through its own connection.
"""

import json
import logging
import sqlite3
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.domain.errors import (
    AiscError,
    NotFound,
    StorageDamaged,
    StorageFull,
    StorageUnavailable,
)
from ai_studio_cam.domain.ports import Vector
from ai_studio_cam.domain.types import (
    BBox,
    Candidate,
    Detection,
    EventReason,
    Image,
    MemoryEvent,
    PendingEmbedding,
    Sighting,
)

logger = logging.getLogger(__name__)

type Values = Sequence[Any] | Mapping[str, Any]

# One tuple of statements per schema version. Never change an entry after a release.
MIGRATIONS = (
    (
        """CREATE TABLE events (id TEXT PRIMARY KEY, captured_at TEXT NOT NULL,
          reason TEXT NOT NULL,
          image_path TEXT NOT NULL UNIQUE, width INTEGER NOT NULL, height INTEGER NOT NULL,
          faces_masked INTEGER NOT NULL, detector_id TEXT NOT NULL)""",
        "CREATE INDEX events_time ON events(captured_at)",
        """CREATE TABLE detections (event_id TEXT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
          class_name TEXT NOT NULL, class_id INTEGER NOT NULL, confidence REAL NOT NULL,
          x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL)""",
        "CREATE INDEX detections_class ON detections(class_name, event_id)",
        # AUTOINCREMENT matters: the search index uses this id, so it must never be reused.
        """CREATE TABLE embeddings (id INTEGER PRIMARY KEY AUTOINCREMENT,
          event_id TEXT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
          encoder_id TEXT NOT NULL,
          status TEXT NOT NULL CHECK(status IN ('pending','ready','failed')),
          vector BLOB, attempts INTEGER NOT NULL DEFAULT 0, error_code TEXT,
          UNIQUE(event_id, encoder_id))""",
        """CREATE TABLE sightings (id INTEGER PRIMARY KEY, class_name TEXT NOT NULL,
          first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
          last_event_id TEXT REFERENCES events(id) ON DELETE SET NULL)""",
        "CREATE INDEX sightings_class ON sightings(class_name, last_seen)",
        "CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    ),
    # Indexes only. Searching 10,000 memories took more than twice as long without them.
    (
        "CREATE INDEX detections_event ON detections(event_id)",
        "CREATE INDEX sightings_event ON sightings(last_event_id)",
        "CREATE INDEX embeddings_status ON embeddings(event_id, encoder_id, status)",
        "DROP INDEX events_time",
        "CREATE INDEX events_time ON events(captured_at, id)",
    ),
)


# How long to wait for another program that uses the database, such as a backup.
BUSY_TIMEOUT_S = 5.0
# An app that was just closed or killed can hold its lock for a moment longer.
CLOSING_TIMEOUT_S = 2.0

# A sighting is written at most every 5 s, so it can lag behind an event by that much.
SIGHTING_LAG = timedelta(seconds=15)


def to_text(time: datetime) -> str:
    """Use a fixed length, so that text order is time order."""
    return time.astimezone(UTC).isoformat(timespec="microseconds")


def _filters(
    objects: Sequence[str], start: datetime | None, end: datetime | None
) -> tuple[str, list[str]]:
    """Return a condition on ``events`` and its values."""
    conditions, values = ["1"], []
    if start is not None:
        conditions.append("captured_at >= ?")
        values.append(to_text(start))
    if end is not None:
        conditions.append("captured_at < ?")
        values.append(to_text(end))
    for name in objects:
        conditions.append("events.id IN (SELECT event_id FROM detections WHERE class_name = ?)")
        values.append(name)
    return " AND ".join(conditions), values


def _detection_row(event_id: str, found: Detection) -> tuple[str | int | float, ...]:
    box = found.bbox
    corners = (box.x1, box.y1, box.x2, box.y2)
    return (event_id, found.class_name, found.class_id, found.confidence, *corners)


def _sighting(row: sqlite3.Row) -> Sighting:
    return Sighting(
        row["class_name"],
        datetime.fromisoformat(row["first_seen"]),
        datetime.fromisoformat(row["last_seen"]),
        row["last_event_id"],
    )


@contextmanager
def _storage_errors(path: Path) -> Iterator[None]:
    """Report problems of the database with the errors that the rest of the app knows."""
    try:
        yield
    except sqlite3.DatabaseError as error:
        # The lowest byte is the kind of error. The others only add details.
        kind = getattr(error, "sqlite_errorcode", 0) & 0xFF
        if kind == sqlite3.SQLITE_FULL:
            raise StorageFull("the disk is full") from error
        if kind in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            raise StorageDamaged(f"{path} is damaged: {error}") from error
        if isinstance(error, sqlite3.OperationalError):
            raise StorageUnavailable(f"cannot use {path}: {error}") from error
        raise


@dataclass(frozen=True, slots=True)
class ReconcileResult:
    files_removed: int
    events_removed: int


class EventRepository:
    def __init__(self, path: Path, store: SnapshotStore, *, encoder_id: str | None = None) -> None:
        """With an ``encoder_id``, every new event is queued for embedding."""
        self._path = path
        self._store = store
        self._encoder_id = encoder_id
        self._local = threading.local()
        self._lock = threading.Lock()
        self._connections: list[tuple[threading.Thread, sqlite3.Connection]] = []
        self._writer_lock: sqlite3.Connection | None = None

    def open(self) -> None:
        """Create or migrate the database. A damaged file is reported and left alone."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            version = self._rows("PRAGMA user_version")[0][0]
            if version > len(MIGRATIONS):
                raise StorageUnavailable(f"{self._path} was created by a newer version of the app")
            for number, statements in enumerate(MIGRATIONS[version:], version + 1):
                with self._transaction() as connection:
                    for statement in statements:
                        connection.execute(statement)
                    connection.execute(f"PRAGMA user_version = {number}")
        except OSError as error:
            raise StorageUnavailable(f"cannot open {self._path}: {error}") from error

    def close(self) -> None:
        """Close the connections of all threads. Call this when no thread uses them."""
        with self._lock:
            for _, connection in self._connections:
                connection.close()
            self._connections.clear()
            self._local = threading.local()
            if self._writer_lock is not None:
                self._writer_lock.close()
                self._writer_lock = None

    def add(
        self,
        image: Image,
        *,
        captured_at: datetime,
        reason: EventReason,
        faces_masked: int,
        detector_id: str,
        detections: Sequence[Detection],
    ) -> MemoryEvent:
        event_id = uuid.uuid4().hex
        image_path = self._store.save(event_id, captured_at, image)
        try:
            height, width = image.shape[:2]
            event = MemoryEvent(
                id=event_id,
                captured_at=captured_at,
                reason=reason,
                image_path=image_path,
                width=width,
                height=height,
                faces_masked=faces_masked,
                detector_id=detector_id,
                detections=tuple(detections),
            )
            with self._transaction() as connection:
                self._insert(connection, event)
        except BaseException:
            self._delete_file(image_path)
            raise
        return event

    def get(self, event_id: str) -> MemoryEvent:
        row = self._row("SELECT * FROM events WHERE id = ?", (event_id,))
        if row is None:
            raise NotFound("there is no such memory")
        return self._event(row)

    def get_many(self, event_ids: Sequence[str]) -> list[MemoryEvent]:
        """Return the events in the given order, without those that no longer exist."""
        events = []
        for event_id in event_ids:
            with suppress(NotFound):
                events.append(self.get(event_id))
        return events

    def candidates(
        self,
        objects: Sequence[str] = (),
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[Candidate]:
        """Return the events that show all the objects, newest first. ``end`` is exclusive."""
        condition, values = _filters(objects, start, end)
        rows = self._rows(
            "SELECT events.id, embeddings.id AS embedding_id FROM events"
            " LEFT JOIN embeddings ON event_id = events.id"
            " AND encoder_id = ? AND status = 'ready'"
            f" WHERE {condition} ORDER BY captured_at DESC, events.id DESC",
            (self._encoder_id, *values),
        )
        return [Candidate(row["id"], row["embedding_id"]) for row in rows]

    def object_counts(
        self, start: datetime | None = None, end: datetime | None = None
    ) -> dict[str, int]:
        """Return in how many events each object was detected, the most frequent first."""
        condition, values = _filters((), start, end)
        rows = self._rows(
            "SELECT class_name, count(DISTINCT event_id) AS number FROM detections"
            f" JOIN events ON events.id = event_id WHERE {condition}"
            " GROUP BY class_name ORDER BY number DESC, class_name",
            values,
        )
        return {row["class_name"]: row["number"] for row in rows}

    def recent(self, limit: int) -> list[MemoryEvent]:
        """Return the newest events first."""
        return self.page(limit)

    def page(
        self,
        limit: int,
        *,
        objects: Sequence[str] = (),
        start: datetime | None = None,
        end: datetime | None = None,
        before: tuple[datetime, str] | None = None,
    ) -> list[MemoryEvent]:
        """Return the newest events first. ``before`` is the time and id of the last one seen.

        An event that arrives between two pages moves nothing, unlike with an offset.
        """
        condition, values = _filters(objects, start, end)
        if before is not None:
            condition += " AND (captured_at, id) < (?, ?)"
            values += [to_text(before[0]), before[1]]
        rows = self._rows(
            f"SELECT * FROM events WHERE {condition} ORDER BY captured_at DESC, id DESC LIMIT ?",
            (*values, limit),
        )
        return [self._event(row) for row in rows]

    def storage_bytes(self) -> int:
        """Return the size of the pictures, which use nearly all of the space."""
        rows = self._rows("SELECT image_path FROM events")
        return sum(self._file_size(row["image_path"]) for row in rows)

    def sightings(self) -> list[Sighting]:
        rows = self._rows("SELECT * FROM sightings ORDER BY last_seen DESC")
        return [_sighting(row) for row in rows]

    def count(self) -> int:
        return int(self._rows("SELECT count(*) FROM events")[0][0])

    def delete_event(self, event_id: str) -> None:
        with self._transaction() as connection:
            row = connection.execute(
                "DELETE FROM events WHERE id = ? RETURNING image_path", (event_id,)
            ).fetchone()
        if row is None:
            raise NotFound("there is no such memory")
        self._delete_file(row["image_path"])

    def delete_all(self) -> None:
        """Delete every memory and sighting, including the traces in the write-ahead log."""
        with self._transaction() as connection:
            connection.execute("DELETE FROM events")
            connection.execute("DELETE FROM sightings")
        for path in list(self._store.iter_paths()):
            self._delete_file(path)
        busy = self._rows("PRAGMA wal_checkpoint(TRUNCATE)")[0][0]
        if busy:
            logger.warning("the database log could not be emptied because it is being read")

    def apply_retention(self, now: datetime, *, max_age: timedelta, max_bytes: int) -> int:
        """Delete what is too old, then the oldest events that exceed the size limit."""
        oldest = to_text(now - max_age)
        with self._transaction() as connection:
            expired = connection.execute(
                "DELETE FROM events WHERE captured_at < ? RETURNING image_path", (oldest,)
            ).fetchall()
            connection.execute("DELETE FROM sightings WHERE last_seen < ?", (oldest,))
        paths = [row["image_path"] for row in expired]

        total = 0
        excess = []
        newest_first = self._rows(
            "SELECT image_path FROM events ORDER BY captured_at DESC, id DESC"
        )
        for row in newest_first:
            total += self._file_size(row["image_path"])
            if total > max_bytes:
                excess.append(row["image_path"])
        with self._transaction() as connection:
            connection.executemany(
                "DELETE FROM events WHERE image_path = ?", [(path,) for path in excess]
            )
        for path in paths + excess:
            self._delete_file(path)
        return len(paths) + len(excess)

    def save_sightings(self, sightings: Sequence[Sighting]) -> None:
        """Add each sighting, or extend it if one with the same start exists."""
        with self._transaction() as connection:
            for seen in sightings:
                key = (seen.class_name, to_text(seen.first_seen))
                updated = connection.execute(
                    "UPDATE sightings SET last_seen = ? WHERE class_name = ? AND first_seen = ?",
                    (to_text(seen.last_seen), *key),
                )
                if updated.rowcount == 0:
                    connection.execute(
                        "INSERT INTO sightings (class_name, first_seen, last_seen, last_event_id)"
                        " VALUES (?, ?, ?, ?)",
                        (*key, to_text(seen.last_seen), seen.last_event_id),
                    )

    def last_sighting(
        self, class_name: str, start: datetime | None = None, end: datetime | None = None
    ) -> Sighting | None:
        """Return the latest one, or the latest that overlaps the time range."""
        row = self._row(
            "SELECT * FROM sightings WHERE class_name = :name"
            " AND (:start IS NULL OR last_seen >= :start)"
            " AND (:end IS NULL OR first_seen < :end)"
            " ORDER BY last_seen DESC LIMIT 1",
            {
                "name": class_name,
                "start": start and to_text(start),
                "end": end and to_text(end),
            },
        )
        return None if row is None else _sighting(row)

    def saved_settings(self) -> dict[str, Any]:
        rows = self._rows("SELECT key, value FROM settings")
        return {row["key"]: json.loads(row["value"]) for row in rows}

    def save_settings(self, settings: Mapping[str, Any]) -> None:
        with self._transaction() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO settings VALUES (?, ?)",
                [(key, json.dumps(value)) for key, value in settings.items()],
            )

    def queue_missing_embeddings(self) -> None:
        """Queue the events that were saved while another encoder, or none, was in use."""
        if self._encoder_id is None:
            return
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO embeddings (event_id, encoder_id, status)"
                " SELECT id, :encoder, 'pending' FROM events WHERE id NOT IN"
                " (SELECT event_id FROM embeddings WHERE encoder_id = :encoder)"
                " ORDER BY captured_at",
                {"encoder": self._encoder_id},
            )

    def ready_embeddings(self) -> tuple[list[int], Vector]:
        rows = self._rows(
            "SELECT id, vector FROM embeddings"
            " WHERE encoder_id = ? AND status = 'ready' ORDER BY id",
            (self._encoder_id,),
        )
        if not rows:
            return [], np.empty((0, 0), np.float32)
        vectors = np.frombuffer(b"".join(row["vector"] for row in rows), "<f4")
        return [row["id"] for row in rows], vectors.reshape(len(rows), -1)

    def ready_embedding_ids(self) -> set[int]:
        rows = self._rows(
            "SELECT id FROM embeddings WHERE encoder_id = ? AND status = 'ready'",
            (self._encoder_id,),
        )
        return {row["id"] for row in rows}

    def next_pending_embedding(self) -> PendingEmbedding | None:
        """Return the newest one that has failed least often."""
        row = self._row(
            "SELECT embeddings.id, image_path FROM embeddings"
            " JOIN events ON events.id = event_id"
            " WHERE encoder_id = ? AND status = 'pending'"
            " ORDER BY attempts, embeddings.id DESC LIMIT 1",
            (self._encoder_id,),
        )
        return None if row is None else PendingEmbedding(row["id"], row["image_path"])

    def save_embedding(self, embedding_id: int, vector: Vector) -> bool:
        """Return False if the memory no longer exists."""
        with self._transaction() as connection:
            updated = connection.execute(
                "UPDATE embeddings SET status = 'ready', vector = ?, error_code = NULL,"
                " attempts = attempts + 1 WHERE id = ?",
                (vector.astype("<f4").tobytes(), embedding_id),
            )
        return updated.rowcount == 1

    def embedding_failed(self, embedding_id: int, code: str, max_attempts: int) -> None:
        with self._transaction() as connection:
            connection.execute(
                "UPDATE embeddings SET attempts = attempts + 1, error_code = ?,"
                " status = CASE WHEN attempts + 1 >= ? THEN 'failed' ELSE 'pending' END"
                " WHERE id = ?",
                (code, max_attempts, embedding_id),
            )

    def reconcile(self) -> ReconcileResult:
        """Repair what a killed process left behind. Run this before anything is saved.

        This also makes the process the only one that may write. A second running app would
        mistake a file that is just being saved for a leftover.
        """
        self._become_writer()
        # Rows can be missing in a damaged file, and then the pictures would be deleted too.
        problem = self._rows("PRAGMA integrity_check(1)")[0][0]
        if problem != "ok":
            raise StorageDamaged(f"{self._path} is damaged: {problem}")
        files = set(self._store.iter_paths())
        rows = self._rows("SELECT image_path FROM events")
        known = {row["image_path"] for row in rows}
        with self._transaction() as connection:
            connection.executemany(
                "DELETE FROM events WHERE image_path = ?", [(path,) for path in known - files]
            )
        for path in files - known:
            self._delete_file(path)
        return ReconcileResult(len(files - known), len(known - files))

    def _become_writer(self) -> None:
        if self._writer_lock is not None:
            return
        # A lock held by SQLite works on every system and ends with the process.
        lock = sqlite3.connect(
            self._path.with_suffix(".lock"),
            timeout=CLOSING_TIMEOUT_S,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            lock.close()
            raise StorageUnavailable("AI Studio Cam is already running") from error
        self._writer_lock = lock

    def _insert(self, connection: sqlite3.Connection, event: MemoryEvent) -> None:
        connection.execute(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.id,
                to_text(event.captured_at),
                event.reason.value,
                event.image_path,
                event.width,
                event.height,
                event.faces_masked,
                event.detector_id,
            ),
        )
        connection.executemany(
            "INSERT INTO detections VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [_detection_row(event.id, found) for found in event.detections],
        )
        # Link the event to the sightings that were open when it was captured.
        connection.executemany(
            "UPDATE sightings SET last_event_id = ?"
            " WHERE class_name = ? AND first_seen <= ? AND last_seen >= ?",
            [
                (
                    event.id,
                    name,
                    to_text(event.captured_at),
                    to_text(event.captured_at - SIGHTING_LAG),
                )
                for name in {found.class_name for found in event.detections}
            ],
        )
        if self._encoder_id is not None:
            connection.execute(
                "INSERT INTO embeddings (event_id, encoder_id, status) VALUES (?, ?, 'pending')",
                (event.id, self._encoder_id),
            )

    def _event(self, row: sqlite3.Row) -> MemoryEvent:
        found = self._rows(
            "SELECT * FROM detections WHERE event_id = ? ORDER BY rowid", (row["id"],)
        )
        return MemoryEvent(
            id=row["id"],
            captured_at=datetime.fromisoformat(row["captured_at"]),
            reason=EventReason(row["reason"]),
            image_path=row["image_path"],
            width=row["width"],
            height=row["height"],
            faces_masked=row["faces_masked"],
            detector_id=row["detector_id"],
            detections=tuple(
                Detection(
                    d["class_id"],
                    d["class_name"],
                    d["confidence"],
                    BBox(d["x1"], d["y1"], d["x2"], d["y2"]),
                )
                for d in found
            ),
        )

    def _file_size(self, path: str) -> int:
        try:
            return self._store.size(path)
        except NotFound:
            return 0

    def _delete_file(self, path: str) -> None:
        """Delete a file that no row refers to. If that fails, ``reconcile`` tries again."""
        try:
            self._store.delete(path)
        except NotFound:
            pass
        except AiscError as error:
            logger.warning("a snapshot file is still on disk until the next start: %s", error)

    def _rows(self, sql: str, values: Values = ()) -> list[sqlite3.Row]:
        with _storage_errors(self._path):
            return self._connection().execute(sql, values).fetchall()

    def _row(self, sql: str, values: Values = ()) -> sqlite3.Row | None:
        """Return the first one. The query should not find many."""
        rows = self._rows(sql, values)
        return rows[0] if rows else None

    def _connection(self) -> sqlite3.Connection:
        connection: sqlite3.Connection | None = getattr(self._local, "connection", None)
        if connection is None:
            # close() may run in another thread, so SQLite must not check the thread.
            connection = sqlite3.connect(
                self._path, timeout=BUSY_TIMEOUT_S, isolation_level=None, check_same_thread=False
            )
            try:
                connection.row_factory = sqlite3.Row
                for pragma in ("journal_mode=WAL", "foreign_keys=ON", "secure_delete=ON"):
                    connection.execute(f"PRAGMA {pragma}")
            except BaseException:
                # Never keep a connection that would ignore foreign keys, for example.
                connection.close()
                raise
            self._keep(connection)
            self._local.connection = connection
        return connection

    @property
    def open_connections(self) -> int:
        with self._lock:
            return len(self._connections)

    def _keep(self, connection: sqlite3.Connection) -> None:
        """Remember it for ``close``, and close the connections of threads that have ended."""
        with self._lock:
            ended = [item for item in self._connections if not item[0].is_alive()]
            self._connections = [item for item in self._connections if item[0].is_alive()]
            self._connections.append((threading.current_thread(), connection))
        for _, old in ended:
            old.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with _storage_errors(self._path):
            connection = self._connection()
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
