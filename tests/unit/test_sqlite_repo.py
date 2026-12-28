import sqlite3
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fakes import detection

from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import MIGRATIONS, EventRepository
from ai_studio_cam.domain.errors import NotFound, StorageDamaged, StorageFull, StorageUnavailable
from ai_studio_cam.domain.types import EventReason, MemoryEvent, Sighting

NOW = datetime(2027, 1, 15, 9, tzinfo=UTC)
IMAGE = np.full((48, 64, 3), 90, np.uint8)


@pytest.fixture
def store(tmp_path: Path) -> SnapshotStore:
    return SnapshotStore(tmp_path / "snapshots")


@pytest.fixture
def repo(tmp_path: Path, store: SnapshotStore) -> Iterator[EventRepository]:
    repository = EventRepository(tmp_path / "memory.db", store, encoder_id="test-encoder")
    repository.open()
    yield repository
    repository.close()


def add(repo: EventRepository, **changes: Any) -> MemoryEvent:
    values: dict[str, Any] = {
        "captured_at": NOW,
        "reason": EventReason.OBJECT_APPEARED,
        "faces_masked": 1,
        "detector_id": "fake",
        "detections": (detection("cup", 41), detection("person", 0)),
    }
    return repo.add(IMAGE, **(values | changes))


def rows(tmp_path: Path, query: str) -> list[tuple[Any, ...]]:
    connection = sqlite3.connect(tmp_path / "memory.db")
    try:
        return connection.execute(query).fetchall()
    finally:
        connection.close()


def test_event_survives_a_round_trip(
    repo: EventRepository, store: SnapshotStore, tmp_path: Path
) -> None:
    event = add(repo)

    assert repo.get(event.id) == event
    assert (event.width, event.height, event.faces_masked) == (64, 48, 1)
    assert store.open(event.image_path)
    assert rows(tmp_path, "SELECT event_id, encoder_id, status FROM embeddings") == [
        (event.id, "test-encoder", "pending")
    ]


def test_event_survives_a_restart(repo: EventRepository, tmp_path: Path) -> None:
    event = add(repo)
    repo.close()

    reopened = EventRepository(tmp_path / "memory.db", SnapshotStore(tmp_path / "snapshots"))
    reopened.open()

    assert reopened.get(event.id) == event
    reopened.close()


def test_recent_events_come_newest_first(repo: EventRepository) -> None:
    times = [NOW, NOW + timedelta(microseconds=1), NOW + timedelta(seconds=1)]
    ids = [add(repo, captured_at=time).id for time in times]

    assert [event.id for event in repo.recent(2)] == [ids[2], ids[1]]


def test_two_events_in_the_same_second_are_both_kept(repo: EventRepository) -> None:
    first, second = add(repo), add(repo)

    assert first.image_path != second.image_path
    assert repo.count() == 2


def test_failure_between_file_and_commit_leaves_neither(
    repo: EventRepository, store: SnapshotStore, tmp_path: Path
) -> None:
    connection = sqlite3.connect(tmp_path / "memory.db")
    connection.execute(
        "CREATE TRIGGER fail BEFORE INSERT ON detections "
        "BEGIN SELECT RAISE(ABORT, 'simulated'); END"
    )
    connection.close()

    with pytest.raises(sqlite3.IntegrityError):
        add(repo)

    assert repo.count() == 0
    assert list(store.iter_paths()) == []


def test_full_database_disk_is_reported_as_storage_full(
    repo: EventRepository, store: SnapshotStore
) -> None:
    connection = repo._connection()
    pages = connection.execute("PRAGMA page_count").fetchone()[0]
    connection.execute(f"PRAGMA max_page_count = {pages}")

    with pytest.raises(StorageFull):
        for _ in range(200):
            add(repo, detections=tuple(detection("cup", 41) for _ in range(50)))

    assert len(list(store.iter_paths())) == repo.count()


def test_reconcile_removes_orphan_files_and_rows_without_a_file(
    repo: EventRepository, store: SnapshotStore, tmp_path: Path
) -> None:
    kept, broken = add(repo), add(repo)
    store.delete(broken.image_path)
    orphan = store.save("f" * 32, NOW, IMAGE)
    (tmp_path / "snapshots" / "2027" / "half.tmp").write_bytes(b"half")

    result = repo.reconcile()

    assert (result.files_removed, result.events_removed) == (2, 1)
    assert [event.id for event in repo.recent(10)] == [kept.id]
    assert list(store.iter_paths()) == [kept.image_path]
    assert not store.exists(orphan)


def test_deleting_an_event_removes_rows_and_file(
    repo: EventRepository, store: SnapshotStore, tmp_path: Path
) -> None:
    kept, deleted = add(repo), add(repo)

    repo.delete_event(deleted.id)

    assert list(store.iter_paths()) == [kept.image_path]
    for table in ("detections", "embeddings"):
        assert {row[0] for row in rows(tmp_path, f"SELECT event_id FROM {table}")} == {kept.id}
    with pytest.raises(NotFound):
        repo.get(deleted.id)
    with pytest.raises(NotFound):
        repo.delete_event(deleted.id)


def test_embedding_ids_are_never_reused(repo: EventRepository, tmp_path: Path) -> None:
    event = add(repo)
    ((first,),) = rows(tmp_path, "SELECT id FROM embeddings")
    repo.delete_event(event.id)
    add(repo)
    ((second,),) = rows(tmp_path, "SELECT id FROM embeddings")

    assert second > first


def test_connection_settings(repo: EventRepository) -> None:
    connection = repo._connection()
    pragmas = ("foreign_keys", "journal_mode", "secure_delete", "busy_timeout", "user_version")

    values = [connection.execute(f"PRAGMA {name}").fetchone()[0] for name in pragmas]

    assert values == [1, "wal", 1, 5000, len(MIGRATIONS)]


def test_other_threads_can_read(repo: EventRepository) -> None:
    event = add(repo)
    found: list[MemoryEvent] = []

    thread = threading.Thread(target=lambda: found.append(repo.get(event.id)))
    thread.start()
    thread.join()

    assert found == [event]


def test_damaged_database_is_reported_and_kept(tmp_path: Path, store: SnapshotStore) -> None:
    path = tmp_path / "memory.db"
    path.write_bytes(b"this is not a database" * 100)
    repository = EventRepository(path, store)

    with pytest.raises(StorageDamaged):
        repository.open()
    repository.close()

    assert path.read_bytes() == b"this is not a database" * 100


def test_database_of_a_newer_version_is_refused(repo: EventRepository, tmp_path: Path) -> None:
    repo.close()
    connection = sqlite3.connect(tmp_path / "memory.db")
    connection.execute("PRAGMA user_version = 99")
    connection.close()

    with pytest.raises(StorageUnavailable, match="newer version"):
        repo.open()


def test_sighting_is_extended_and_keeps_its_event(repo: EventRepository) -> None:
    repo.save_sightings([Sighting("cup", NOW, NOW, None)])
    event = add(repo, captured_at=NOW + timedelta(seconds=1))
    later = NOW + timedelta(seconds=5)

    repo.save_sightings([Sighting("cup", NOW, later, None)])

    assert repo.last_sighting("cup") == Sighting("cup", NOW, later, event.id)
    assert repo.last_sighting("book") is None


def test_event_is_not_linked_to_an_old_sighting(repo: EventRepository) -> None:
    old = NOW - timedelta(days=1)
    repo.save_sightings([Sighting("cup", old, old, None)])

    add(repo)

    assert repo.last_sighting("cup") == Sighting("cup", old, old, None)


def test_deleting_an_event_keeps_the_sighting(repo: EventRepository) -> None:
    repo.save_sightings([Sighting("cup", NOW, NOW, None)])
    repo.delete_event(add(repo).id)

    assert repo.last_sighting("cup") == Sighting("cup", NOW, NOW, None)


def test_sighting_from_three_days_and_500_events_ago_is_found(repo: EventRepository) -> None:
    seen = NOW - timedelta(days=3)
    repo.save_sightings([Sighting("cell phone", seen, seen, None)])
    for number in range(500):
        add(repo, captured_at=seen + timedelta(minutes=number + 1), detections=())

    found = repo.last_sighting("cell phone")

    assert found is not None
    assert found.last_seen == seen


def test_retention_removes_old_events_and_sightings(
    repo: EventRepository, store: SnapshotStore
) -> None:
    day = timedelta(days=1)
    repo.save_sightings(
        [
            Sighting("old", NOW - 9 * day, NOW - 8 * day, None),
            Sighting("still here", NOW - 9 * day, NOW, None),
        ]
    )
    add(repo, captured_at=NOW - 8 * day)
    kept = add(repo, captured_at=NOW - 6 * day)

    assert repo.apply_retention(NOW, max_age=7 * day, max_bytes=10**9) == 1

    assert [event.id for event in repo.recent(10)] == [kept.id]
    assert list(store.iter_paths()) == [kept.image_path]
    assert repo.last_sighting("old") is None
    assert repo.last_sighting("still here") is not None


def test_retention_removes_the_oldest_events_beyond_the_size_limit(
    repo: EventRepository, store: SnapshotStore
) -> None:
    events = [add(repo, captured_at=NOW + timedelta(seconds=n)) for n in range(5)]
    size = store.size(events[0].image_path)

    removed = repo.apply_retention(NOW, max_age=timedelta(days=7), max_bytes=size * 2)

    assert removed == 3
    assert [event.id for event in repo.recent(10)] == [events[4].id, events[3].id]
    assert len(list(store.iter_paths())) == 2


def test_delete_all_leaves_no_row_file_or_log(
    repo: EventRepository, store: SnapshotStore, tmp_path: Path
) -> None:
    repo.save_sightings([Sighting("cup", NOW, NOW, None)])
    for _ in range(3):
        add(repo)

    repo.delete_all()

    assert list(store.iter_paths()) == []
    for table in ("events", "detections", "embeddings", "sightings"):
        assert rows(tmp_path, f"SELECT * FROM {table}") == []
    assert (tmp_path / "memory.db-wal").stat().st_size == 0
    assert b"cup" not in (tmp_path / "memory.db").read_bytes()


def test_second_running_app_cannot_clean_up_files_of_the_first(
    repo: EventRepository, store: SnapshotStore, tmp_path: Path
) -> None:
    repo.reconcile()
    repo.reconcile()
    being_saved = store.save("f" * 32, NOW, IMAGE)
    second = EventRepository(tmp_path / "memory.db", store)
    second.open()

    with pytest.raises(StorageUnavailable, match="already running"):
        second.reconcile()
    assert store.exists(being_saved)

    repo.close()
    assert second.reconcile().files_removed == 1
    second.close()


def test_missing_rows_in_a_damaged_file_do_not_delete_pictures(
    repo: EventRepository, store: SnapshotStore, tmp_path: Path
) -> None:
    """An index that disagrees with its table reads without an error, but rows are lost."""
    add(repo)
    repo.close()
    connection = sqlite3.connect(tmp_path / "memory.db", isolation_level=None)
    connection.execute("PRAGMA writable_schema = ON")
    connection.execute("CREATE TABLE empty_table (x)")
    connection.execute("CREATE INDEX empty_index ON empty_table (x)")
    # The second index of the table is the one on image_path.
    changed = connection.execute(
        "UPDATE sqlite_schema SET rootpage ="
        " (SELECT rootpage FROM sqlite_schema WHERE name = 'empty_index')"
        " WHERE name = 'sqlite_autoindex_events_2'"
    )
    assert changed.rowcount == 1
    connection.execute("DELETE FROM sqlite_schema WHERE tbl_name = 'empty_table'")
    connection.close()
    pictures = list(store.iter_paths())
    repo.open()
    assert repo.storage_bytes() == 0, "this damage does not hide the rows"

    with pytest.raises(StorageDamaged):
        repo.reconcile()

    assert list(store.iter_paths()) == pictures


def test_a_connection_that_could_not_be_set_up_is_not_used_later(
    tmp_path: Path, store: SnapshotStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It would ignore foreign keys, so deleting a memory would leave its objects behind."""
    monkeypatch.setattr("ai_studio_cam.adapters.sqlite_repo.BUSY_TIMEOUT_S", 0.05)
    other = sqlite3.connect(tmp_path / "memory.db", isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    repo = EventRepository(tmp_path / "memory.db", store)
    with pytest.raises(StorageUnavailable):
        repo.open()
    other.close()

    repo.open()
    repo.delete_event(add(repo).id)

    assert rows(tmp_path, "SELECT count(*) FROM detections") == [(0,)]
    repo.close()


def test_database_of_the_first_version_is_upgraded(tmp_path: Path, store: SnapshotStore) -> None:
    connection = sqlite3.connect(tmp_path / "memory.db", isolation_level=None)
    for statement in MIGRATIONS[0]:
        connection.execute(statement)
    connection.execute("PRAGMA user_version = 1")
    taken = "2027-01-15T09:00:00.000000+00:00"
    connection.execute(
        f"INSERT INTO events VALUES ('a', '{taken}', 'manual', 'a.jpg', 1, 1, 0, 'd')"
    )
    connection.close()
    repo = EventRepository(tmp_path / "memory.db", store)

    repo.open()

    assert repo.get("a").captured_at == NOW
    assert rows(tmp_path, "PRAGMA user_version") == [(len(MIGRATIONS),)]
    repo.close()


@pytest.mark.parametrize(
    "use",
    [
        lambda repo, event: repo.get(event.id),
        lambda repo, event: repo.candidates(),
        lambda repo, event: repo.candidates(["cup"], NOW, NOW + timedelta(days=1)),
        lambda repo, event: repo.page(10),
        lambda repo, event: repo.last_sighting("cup"),
        lambda repo, event: repo.delete_event(event.id),
    ],
    ids=["get", "candidates", "filtered candidates", "page", "last sighting", "delete"],
)
def test_no_table_is_read_completely(
    repo: EventRepository, use: Callable[[EventRepository, MemoryEvent], object]
) -> None:
    """With 10,000 memories, a search or a delete would become slow."""
    event = add(repo)
    connection = repo._connection()
    statements: list[str] = []
    connection.set_trace_callback(statements.append)
    use(repo, event)
    connection.set_trace_callback(None)

    plans = [
        step["detail"]
        for statement in statements
        if statement.startswith(("SELECT", "DELETE"))
        for step in connection.execute(f"EXPLAIN QUERY PLAN {statement}")
    ]
    if any(statement.startswith("DELETE") for statement in statements):
        # What deleting an event also has to find, which the plan does not mention.
        children = "SELECT rowid FROM detections WHERE event_id = 'a'"
        plans += [step["detail"] for step in connection.execute(f"EXPLAIN QUERY PLAN {children}")]
        children = "SELECT rowid FROM sightings WHERE last_event_id = 'a'"
        plans += [step["detail"] for step in connection.execute(f"EXPLAIN QUERY PLAN {children}")]

    assert plans
    assert [plan for plan in plans if plan.startswith("SCAN") and "USING" not in plan] == []
    # Reading rows of this table is slow, because each holds a vector.
    assert [plan for plan in plans if "embeddings" in plan and "COVERING" not in plan] == []


def test_opening_waits_for_an_app_that_is_just_closing(tmp_path: Path) -> None:
    """Otherwise a quick restart says that the app is already running."""
    store = SnapshotStore(tmp_path / "snapshots")
    old, new = (EventRepository(tmp_path / "memory.db", store) for _ in range(2))
    old.open()
    old.reconcile()
    closing = threading.Timer(0.3, old.close)
    closing.start()

    new.open()
    new.reconcile()

    closing.join()
    new.close()
