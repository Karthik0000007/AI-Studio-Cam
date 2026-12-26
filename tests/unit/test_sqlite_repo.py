import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fakes import detection

from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.domain.errors import NotFound, StorageDamaged, StorageFull, StorageUnavailable
from ai_studio_cam.domain.types import EventReason, MemoryEvent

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

    assert values == [1, "wal", 1, 5000, 1]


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
