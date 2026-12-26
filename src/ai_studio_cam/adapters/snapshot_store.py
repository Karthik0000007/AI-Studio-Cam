"""Snapshot images on disk, one JPEG per event."""

import errno
import os
import re
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import cv2

from ai_studio_cam.domain.errors import NotFound, StorageFull, StorageUnavailable
from ai_studio_cam.domain.types import Image

JPEG_QUALITY = 90
_DISK_FULL = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
_WINDOWS_DISK_FULL = {39, 112}


def storage_error(error: OSError) -> StorageFull | StorageUnavailable:
    if error.errno in _DISK_FULL or getattr(error, "winerror", None) in _WINDOWS_DISK_FULL:
        return StorageFull("the disk is full")
    return StorageUnavailable(str(error))


class SnapshotStore:
    """Paths given out and accepted here are relative and use forward slashes."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def save(self, event_id: str, captured_at: datetime, image: Image) -> str:
        """Write the image completely or not at all."""
        if not re.fullmatch(r"[0-9a-f]{32}", event_id):
            raise ValueError("an event id is 32 lowercase hexadecimal characters")
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise ValueError("the image cannot be stored as JPEG")
        relative = f"{captured_at.astimezone(UTC):%Y/%m/%d}/{event_id}.jpg"
        target = self._folder / relative
        temporary: Path | None = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(suffix=".tmp", dir=target.parent)
            temporary = Path(name)
            with os.fdopen(handle, "wb") as file:
                file.write(encoded.tobytes())
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(target)
        except OSError as error:
            raise storage_error(error) from error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return relative

    def open(self, relative: str) -> bytes:
        return self._existing(relative).read_bytes()

    def size(self, relative: str) -> int:
        return self._existing(relative).stat().st_size

    def exists(self, relative: str) -> bool:
        try:
            self._existing(relative)
        except NotFound:
            return False
        return True

    def delete(self, relative: str) -> None:
        try:
            self._existing(relative).unlink()
        except OSError as error:
            raise StorageUnavailable(f"cannot delete a snapshot: {error}") from error

    def iter_paths(self) -> Iterator[str]:
        """Yield every file, including temporary files left by a killed process."""
        for path in self._folder.rglob("*"):
            if path.is_file():
                yield path.relative_to(self._folder).as_posix()

    def _existing(self, relative: str) -> Path:
        root = self._folder.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise NotFound("there is no such snapshot")
        return path
