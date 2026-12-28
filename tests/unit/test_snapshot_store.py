import errno
import uuid
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.domain.errors import NotFound, StorageFull, StorageUnavailable

NOW = datetime(2027, 1, 5, 23, 30, tzinfo=UTC)
IMAGE = np.full((48, 64, 3), 90, np.uint8)


@pytest.fixture
def store(tmp_path: Path) -> SnapshotStore:
    return SnapshotStore(tmp_path / "snapshots")


def new_id() -> str:
    return uuid.uuid4().hex


def test_saved_image_can_be_opened(store: SnapshotStore, tmp_path: Path) -> None:
    event_id = new_id()

    path = store.save(event_id, NOW, IMAGE)

    assert path == f"2027/01/05/{event_id}.jpg"
    image = cv2.imdecode(np.frombuffer(store.open(path), np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    assert image.shape == IMAGE.shape
    assert store.size(path) == (tmp_path / "snapshots" / path).stat().st_size


def test_two_saves_in_the_same_second_give_two_files(store: SnapshotStore) -> None:
    paths = {store.save(new_id(), NOW, IMAGE) for _ in range(2)}

    assert set(store.iter_paths()) == paths
    assert len(paths) == 2


@pytest.mark.parametrize(
    ("code", "expected"), [(errno.ENOSPC, StorageFull), (errno.EACCES, StorageUnavailable)]
)
def test_failed_write_leaves_no_temporary_file(
    store: SnapshotStore,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    expected: type[Exception],
) -> None:
    def fail(descriptor: int) -> None:
        raise OSError(code, "simulated")

    monkeypatch.setattr("os.fsync", fail)

    with pytest.raises(expected):
        store.save(new_id(), NOW, IMAGE)
    assert list(store.iter_paths()) == []


@pytest.mark.parametrize(
    "path", ["../../etc/passwd", "../secret.txt", "/etc/passwd", "C:/Windows/win.ini", "", "2027"]
)
def test_paths_outside_the_store_are_not_found(
    store: SnapshotStore, tmp_path: Path, path: str
) -> None:
    store.save(new_id(), NOW, IMAGE)
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")

    with pytest.raises(NotFound):
        store.open(path)
    with pytest.raises(NotFound):
        store.delete(path)
    assert (tmp_path / "secret.txt").exists()


def test_deleted_image_is_gone(store: SnapshotStore) -> None:
    path = store.save(new_id(), NOW, IMAGE)

    store.delete(path)

    assert list(store.iter_paths()) == []
    with pytest.raises(NotFound):
        store.open(path)


def test_event_id_cannot_change_the_folder(store: SnapshotStore) -> None:
    with pytest.raises(ValueError):
        store.save("../../evil", NOW, IMAGE)
