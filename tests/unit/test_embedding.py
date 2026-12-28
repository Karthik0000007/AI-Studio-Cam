import sqlite3
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fakes import FakeEncoder, FakeMasker, frame_result, wait_until

from ai_studio_cam.adapters.faiss_index import FaissIndex
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.domain.errors import ModelMissing
from ai_studio_cam.domain.events import EventSelector
from ai_studio_cam.domain.types import ComponentState
from ai_studio_cam.runtime.embedding import Embedder
from ai_studio_cam.runtime.memory_worker import MemoryWorker


class App:
    """The memory worker with an encoder, over one data folder."""

    def __init__(self, folder: Path, encoder: FakeEncoder, encoder_id: str | None = "fake") -> None:
        self.store = SnapshotStore(folder / "snapshots")
        self.repo = EventRepository(folder / "memory.db", self.store, encoder_id=encoder_id)
        self.index = FaissIndex()
        self.embedder = Embedder(self.repo, encoder, self.index, self.store) if encoder_id else None
        self.worker = MemoryWorker(
            self.repo, FakeMasker(), EventSelector(0), masking=False, embedder=self.embedder
        )
        self.worker.start()

    def save(self, number: int = 1) -> str:
        return self.worker.snapshot(frame_result(number=number)).id


@pytest.fixture
def encoder() -> FakeEncoder:
    return FakeEncoder()


@pytest.fixture
def start(tmp_path: Path, encoder: FakeEncoder) -> Iterator[Callable[..., App]]:
    apps: list[App] = []

    def create(**options: str | None) -> App:
        apps.append(App(tmp_path, encoder, **options))
        return apps[-1]

    yield create
    for app in apps:
        app.worker.stop()


def statuses(tmp_path: Path) -> list[tuple[str, int, str | None]]:
    connection = sqlite3.connect(tmp_path / "memory.db")
    try:
        return connection.execute(
            "SELECT status, attempts, error_code FROM embeddings ORDER BY id"
        ).fetchall()
    finally:
        connection.close()


def test_saved_memories_enter_the_index(start: Callable[..., App], tmp_path: Path) -> None:
    app = start()

    app.save(1)
    app.save(2)

    wait_until(lambda: app.index.size == 2)
    assert statuses(tmp_path) == [("ready", 1, None)] * 2
    assert app.embedder is not None
    assert app.embedder.status().state is ComponentState.READY


def test_index_is_rebuilt_from_the_database_without_the_model(
    start: Callable[..., App], encoder: FakeEncoder
) -> None:
    first = start()
    for number in range(3):
        first.save(number)
    wait_until(lambda: first.index.size == 3)
    first.worker.stop()
    encoder.load_error = ModelMissing("gone")

    assert start().index.size == 3
    assert encoder.images == 3


def test_memories_saved_before_a_restart_are_embedded_after_it(
    start: Callable[..., App], encoder: FakeEncoder
) -> None:
    encoder.load_error = ModelMissing("not fetched yet")
    first = start()
    first.save()
    first.worker.stop()
    encoder.load_error = None

    second = start()

    wait_until(lambda: second.index.size == 1)


def test_memories_saved_without_any_encoder_are_embedded_later(start: Callable[..., App]) -> None:
    first = start(encoder_id=None)
    first.save()
    first.worker.stop()

    second = start()

    wait_until(lambda: second.index.size == 1)


def test_missing_encoder_is_reported_and_saving_still_works(
    start: Callable[..., App], encoder: FakeEncoder, tmp_path: Path
) -> None:
    encoder.load_error = ModelMissing("run aisc models fetch")
    app = start()

    app.save()

    assert app.embedder is not None
    embedder = app.embedder
    wait_until(lambda: embedder.status().state is ComponentState.FAILED)
    assert embedder.status().code == "model_missing"
    assert app.worker.status().state is ComponentState.READY
    assert embedder.encode_text("cup") is None
    assert statuses(tmp_path) == [("pending", 0, None)]


def test_event_deleted_while_encoding_never_enters_the_index(
    start: Callable[..., App], encoder: FakeEncoder
) -> None:
    app = start()
    encoding, go_on = threading.Event(), threading.Event()

    def wait() -> None:
        encoding.set()
        assert go_on.wait(5)

    encoder.before_image = wait
    event_id = app.save()
    assert encoding.wait(5)
    deleting = threading.Thread(target=lambda: app.worker.delete_event(event_id))
    deleting.start()
    go_on.set()
    deleting.join(5)

    app.worker.wait_until_saved()
    assert app.index.size == 0


def test_vector_of_a_row_that_disappeared_is_dropped(
    start: Callable[..., App], encoder: FakeEncoder
) -> None:
    app = start()
    encoder.before_image = lambda: app.repo.delete_event(app.repo.recent(1)[0].id)

    app.save()
    wait_until(lambda: encoder.images == 1)
    app.worker.wait_until_saved()

    assert app.index.size == 0


@pytest.mark.parametrize("everything", [True, False])
def test_deleting_removes_vectors(start: Callable[..., App], everything: bool) -> None:
    app = start()
    ids = [app.save(number) for number in range(3)]
    wait_until(lambda: app.index.size == 3)

    if everything:
        app.worker.delete_all()
    else:
        app.worker.delete_event(ids[0])

    assert app.index.size == (0 if everything else 2)


def test_encoding_is_tried_three_times(
    start: Callable[..., App], encoder: FakeEncoder, tmp_path: Path
) -> None:
    app = start()

    def fail() -> None:
        raise RuntimeError("no")

    encoder.before_image = fail
    app.save()

    wait_until(lambda: statuses(tmp_path) == [("failed", 3, "internal_error")])
    encoder.before_image = lambda: None
    app.save(2)
    wait_until(lambda: app.index.size == 1)
    assert encoder.images == 4


def test_waiting_snapshots_come_before_embedding(
    start: Callable[..., App], encoder: FakeEncoder
) -> None:
    app = start()
    encoding, go_on = threading.Event(), threading.Event()
    counts: list[int] = []

    def wait() -> None:
        encoding.set()
        assert go_on.wait(5)
        counts.append(app.repo.count())

    encoder.before_image = wait
    app.save()
    assert encoding.wait(5)
    # Two more events wait while the first one is encoded.
    for number, classes in enumerate([("cup",)] * 5 + [("cup", "book")] * 5, 1):
        app.worker.observe(frame_result(classes, number))
    go_on.set()

    wait_until(lambda: len(counts) >= 2)
    assert counts[:2] == [1, 3]


def test_storage_error_while_embedding_is_retried_later(
    start: Callable[..., App], encoder: FakeEncoder, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = start()
    original = app.repo.save_embedding
    calls: list[int] = []

    def fail_once(embedding_id: int, vector: object) -> bool:
        calls.append(embedding_id)
        if len(calls) == 1:
            raise sqlite3.OperationalError("disk I/O error")
        return original(embedding_id, vector)  # type: ignore[arg-type]

    monkeypatch.setattr(app.repo, "save_embedding", fail_once)
    app.save(1)
    wait_until(lambda: len(calls) == 1)

    app.save(2)

    wait_until(lambda: app.index.size == 2)
