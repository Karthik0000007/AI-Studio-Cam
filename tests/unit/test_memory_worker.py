import threading
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from fakes import FakeMasker, frame_result, wait_until

from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.domain.errors import (
    FaceMaskingUnavailable,
    MemoryBusy,
    MemoryDisabled,
    ModelMissing,
    NotFound,
    StorageDamaged,
    StorageFull,
    StorageUnavailable,
)
from ai_studio_cam.domain.events import EventSelector
from ai_studio_cam.domain.types import ComponentState, EventReason
from ai_studio_cam.runtime.memory_worker import MemoryWorker, Retention

type MakeWorker = Callable[..., MemoryWorker]


@pytest.fixture
def store(tmp_path: Path) -> SnapshotStore:
    return SnapshotStore(tmp_path / "snapshots")


@pytest.fixture
def repo(tmp_path: Path, store: SnapshotStore) -> Iterator[EventRepository]:
    repository = EventRepository(tmp_path / "memory.db", store)
    yield repository
    repository.close()


@pytest.fixture
def masker() -> FakeMasker:
    return FakeMasker()


@pytest.fixture
def make(repo: EventRepository, masker: FakeMasker) -> Iterator[MakeWorker]:
    workers: list[MemoryWorker] = []

    def build(**options: object) -> MemoryWorker:
        worker = MemoryWorker(repo, masker, EventSelector(cooldown_s=0), **options)  # type: ignore[arg-type]
        workers.append(worker)
        worker.start()
        return worker

    yield build
    for worker in workers:
        worker.stop()


def show(worker: MemoryWorker, *classes: str, start: int = 1, count: int = 5) -> None:
    for number in range(start, start + count):
        worker.observe(frame_result(classes, number))


class Gate:
    """Holds the memory thread inside a save until it is opened."""

    def __init__(self, repo: EventRepository, monkeypatch: pytest.MonkeyPatch) -> None:
        self.entered = threading.Event()
        self.open = threading.Event()
        real_add = repo.add

        def add(*args: object, **options: object) -> object:
            self.entered.set()
            assert self.open.wait(5)
            return real_add(*args, **options)  # type: ignore[arg-type]

        monkeypatch.setattr(repo, "add", add)


def test_event_is_saved_with_the_masked_image(
    make: MakeWorker, repo: EventRepository, store: SnapshotStore
) -> None:
    worker = make()

    show(worker, "cup", "person")
    wait_until(lambda: repo.count() == 1)

    (event,) = repo.recent(5)
    assert event.reason is EventReason.OBJECT_APPEARED
    assert event.faces_masked == 1
    assert {found.class_name for found in event.detections} == {"cup", "person"}
    image = cv2.imdecode(np.frombuffer(store.open(event.image_path), np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    assert image.min() > 250
    assert worker.status().state is ComponentState.READY


def test_manual_snapshot_returns_the_saved_event(make: MakeWorker, repo: EventRepository) -> None:
    event = make().snapshot(frame_result())

    assert event.reason is EventReason.MANUAL
    assert repo.get(event.id) == event


def test_nothing_is_saved_while_memory_is_off(make: MakeWorker, repo: EventRepository) -> None:
    worker = make(enabled=False)

    show(worker, "cup")
    with pytest.raises(MemoryDisabled):
        worker.snapshot(frame_result())
    worker.stop()

    repo.open()
    assert repo.count() == 0


def test_memory_can_be_turned_on_and_off(make: MakeWorker, repo: EventRepository) -> None:
    worker = make(enabled=False)
    worker.set_enabled(True)
    show(worker, "cup")
    wait_until(lambda: repo.count() == 1)

    worker.set_enabled(False)
    show(worker, "cup", "book", start=10)
    worker.set_enabled(True)
    show(worker, "cup", start=20)

    wait_until(lambda: repo.count() == 2)


def test_person_is_not_saved_without_the_face_model(
    make: MakeWorker, repo: EventRepository, masker: FakeMasker
) -> None:
    masker.load_error = ModelMissing("not installed")
    worker = make()
    status = worker.status()
    assert (status.state, status.code) == (ComponentState.DEGRADED, "face_masking_unavailable")

    show(worker, "person", "cup")
    with pytest.raises(FaceMaskingUnavailable):
        worker.snapshot(frame_result(("person",)))
    event = worker.snapshot(frame_result(("cup",)))

    assert [saved.id for saved in repo.recent(10)] == [event.id]
    assert event.faces_masked == 0
    assert worker.status().code == "face_masking_unavailable"


def test_face_model_installed_later_is_used(make: MakeWorker, masker: FakeMasker) -> None:
    masker.load_error = ModelMissing("not installed")
    worker = make()
    masker.load_error = None

    event = worker.snapshot(frame_result(("person",)))

    assert event.faces_masked == 1
    assert worker.status().state is ComponentState.READY


def test_person_is_not_saved_when_masking_fails(
    make: MakeWorker, repo: EventRepository, masker: FakeMasker
) -> None:
    masker.mask_error = RuntimeError("bug")
    worker = make()

    with pytest.raises(FaceMaskingUnavailable):
        worker.snapshot(frame_result(("person",)))

    assert repo.count() == 0
    assert worker.status().code == "face_masking_unavailable"


def test_masking_can_be_turned_off_by_the_user(make: MakeWorker, masker: FakeMasker) -> None:
    masker.load_error = ModelMissing("not installed")
    worker = make(masking=False)

    assert worker.snapshot(frame_result(("person",))).faces_masked == 0
    assert worker.status().state is ComponentState.READY


def test_full_queue_drops_automatic_events_and_refuses_manual_ones(
    make: MakeWorker, repo: EventRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = Gate(repo, monkeypatch)
    worker = make(maxsize=2)
    names = ("a", "b", "c", "d", "e")
    show(worker, names[0], count=3)
    assert gate.entered.wait(5)

    for index in range(1, 5):
        show(worker, *names[: index + 1], start=index * 10, count=3)
    with pytest.raises(MemoryBusy):
        worker.snapshot(frame_result())

    assert worker.dropped_events == 2
    gate.open.set()
    wait_until(lambda: repo.count() == 3)


def test_full_disk_is_reported_and_recovers(
    make: MakeWorker, repo: EventRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = make()
    with monkeypatch.context() as patch:

        def full(*args: object, **options: object) -> None:
            raise StorageFull("the disk is full")

        patch.setattr(repo, "add", full)
        show(worker, "cup")
        with pytest.raises(StorageFull):
            worker.snapshot(frame_result())
        assert worker.status().code == "storage_full"

    worker.snapshot(frame_result())

    assert worker.status().state is ComponentState.READY


def test_unexpected_error_does_not_stop_the_worker(
    make: MakeWorker, repo: EventRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = make()
    with monkeypatch.context() as patch:

        def broken(*args: object, **options: object) -> None:
            raise RuntimeError("bug")

        patch.setattr(repo, "add", broken)
        with pytest.raises(RuntimeError):
            worker.snapshot(frame_result())

    assert worker.snapshot(frame_result())


def test_waiting_events_are_saved_before_stopping(
    make: MakeWorker, repo: EventRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = Gate(repo, monkeypatch)
    worker = make()
    show(worker, "cup", count=3)
    show(worker, "cup", "book", start=10, count=3)
    assert gate.entered.wait(5)
    gate.open.set()

    worker.stop()

    repo.open()
    assert repo.count() == 2


def test_leftovers_are_removed_at_startup(make: MakeWorker, store: SnapshotStore) -> None:
    store.save("f" * 32, frame_result().frame.captured_at, frame_result().frame.image)

    make()

    assert list(store.iter_paths()) == []


def test_damaged_database_fails_without_stopping_anything_else(
    make: MakeWorker, tmp_path: Path
) -> None:
    (tmp_path / "memory.db").write_bytes(b"not a database" * 100)
    before = threading.active_count()

    worker = make()

    assert worker.status().state is ComponentState.FAILED
    assert worker.status().code == "storage_damaged"
    show(worker, "cup")
    # Not "saving is turned off", which would send the user to the wrong setting.
    with pytest.raises(StorageDamaged):
        worker.snapshot(frame_result())
    assert threading.active_count() == before


def test_masking_error_is_cleared_when_masking_works_again(
    make: MakeWorker, masker: FakeMasker
) -> None:
    masker.mask_error = RuntimeError("one bad frame")
    worker = make()
    worker.snapshot(frame_result(("cup",)))
    assert worker.status().code == "face_masking_unavailable"
    masker.mask_error = None

    worker.snapshot(frame_result(("cup",)))

    assert worker.status().state is ComponentState.READY


def test_two_hours_with_one_snapshot_are_last_seen_now(
    make: MakeWorker, repo: EventRepository
) -> None:
    worker = make()
    two_hours_s = 7200

    for number in range(two_hours_s // 2 + 1):
        worker.observe(frame_result(("cell phone",), number, seconds=number * 2))
    worker.wait_until_saved()

    now = frame_result(seconds=two_hours_s).frame.captured_at
    sighting = repo.last_sighting("cell phone")
    assert sighting is not None
    assert (now - sighting.last_seen).total_seconds() <= 5
    assert repo.count() == 1
    assert sighting.last_event_id == repo.recent(1)[0].id


def test_no_sighting_is_written_while_memory_is_off(
    make: MakeWorker, repo: EventRepository
) -> None:
    worker = make(enabled=False)

    show(worker, "cup", count=100)
    worker.wait_until_saved()

    assert repo.last_sighting("cup") is None


@pytest.mark.parametrize("action", ["turn off", "stop"])
def test_open_sightings_are_written_at_the_end(
    make: MakeWorker, repo: EventRepository, action: str
) -> None:
    worker = make()
    show(worker, "cup", count=30)

    if action == "stop":
        worker.stop()
        repo.open()
    else:
        worker.set_enabled(False)
        worker.wait_until_saved()

    sighting = repo.last_sighting("cup")
    assert sighting is not None
    assert sighting.last_seen == frame_result(number=30).frame.captured_at


def test_object_in_a_picture_the_user_saved_counts_as_seen(
    make: MakeWorker, repo: EventRepository
) -> None:
    worker = make()
    first = frame_result(("cup",), 1)
    worker.observe(first)  # One frame is not enough for the tracker to trust the detection.

    event = worker.snapshot(first)

    sighting = repo.last_sighting("cup")
    assert sighting is not None
    assert (sighting.last_seen, sighting.last_event_id) == (first.frame.captured_at, event.id)

    show(worker, "cup", start=2, count=5)
    worker.set_enabled(False)
    worker.wait_until_saved()
    sighting = repo.last_sighting("cup")
    assert sighting is not None
    assert sighting.first_seen == first.frame.captured_at
    assert sighting.last_seen == frame_result(number=6).frame.captured_at


def test_event_can_be_deleted(make: MakeWorker, repo: EventRepository) -> None:
    worker = make()
    event = worker.snapshot(frame_result())

    worker.delete_event(event.id)

    assert repo.count() == 0
    with pytest.raises(NotFound):
        worker.delete_event(event.id)


def test_delete_all_forgets_what_was_seen_before(
    make: MakeWorker, repo: EventRepository, store: SnapshotStore
) -> None:
    worker = make()
    show(worker, "cup", count=30)

    worker.delete_all()
    assert repo.count() == 0
    assert list(store.iter_paths()) == []
    assert repo.last_sighting("cup") is None
    show(worker, "cup", start=31, count=10)
    worker.wait_until_saved()

    sighting = repo.last_sighting("cup")
    assert sighting is not None
    assert sighting.first_seen == frame_result(number=31).frame.captured_at


def test_memories_can_be_deleted_while_saving_is_off(
    make: MakeWorker, repo: EventRepository
) -> None:
    worker = make()
    worker.snapshot(frame_result())
    worker.set_enabled(False)

    worker.delete_all()

    assert repo.count() == 0


def test_deleting_after_stop_is_an_error_and_does_not_wait(make: MakeWorker) -> None:
    worker = make()
    worker.stop()

    with pytest.raises(StorageUnavailable):
        worker.delete_all()


def test_retention_runs_at_startup_and_repeatedly(make: MakeWorker, repo: EventRepository) -> None:
    now = frame_result().frame.captured_at + timedelta(days=8)
    repo.open()
    result = frame_result()

    def add_old_event() -> None:
        repo.add(
            result.frame.image,
            captured_at=result.frame.captured_at,
            reason=EventReason.MANUAL,
            faces_masked=0,
            detector_id="fake",
            detections=(),
        )

    add_old_event()
    make(retention=Retention(timedelta(days=7), 10**9), retention_every_s=0.05, now=lambda: now)
    assert repo.count() == 0

    add_old_event()
    wait_until(lambda: repo.count() == 0)


def test_sightings_do_not_use_up_the_places_for_events(
    make: MakeWorker, repo: EventRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = Gate(repo, monkeypatch)
    worker = make(maxsize=1)
    show(worker, "cup", count=3)
    assert gate.entered.wait(5)

    show(worker, "cup", start=10, count=300)
    show(worker, "cup", "book", start=310, count=5)
    gate.open.set()
    worker.wait_until_saved()

    assert worker.dropped_events == 0
    book = repo.last_sighting("book")
    assert book is not None
    assert book.last_event_id == repo.recent(1)[0].id
    cup = repo.last_sighting("cup")
    assert cup is not None
    assert cup.last_seen >= frame_result(number=300).frame.captured_at
