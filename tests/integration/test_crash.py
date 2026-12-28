"""Killing the app while it saves must never leave a row without its image."""

import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository

WRITER = """
import sys
from datetime import UTC, datetime
from pathlib import Path
import numpy as np
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.domain.types import BBox, Detection, EventReason

folder = Path(sys.argv[1])
repo = EventRepository(folder / "memory.db", SnapshotStore(folder / "snapshots"), encoder_id="e")
repo.open()
repo.reconcile()
image = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
found = (Detection(41, "cup", 0.9, BBox(1, 1, 5, 5)),)
print("ready", flush=True)
while True:
    repo.add(image, captured_at=datetime.now(UTC), reason=EventReason.MANUAL, faces_masked=0,
             detector_id="fake", detections=found)
"""
KILLS_PER_FOLDER = 5


def kill_repeatedly(folder: Path) -> tuple[int, int]:
    """Return how many events were saved and how many leftover files were found."""
    folder.mkdir()
    timing = random.Random(folder.name)
    leftovers = 0
    for _ in range(KILLS_PER_FOLDER):
        process = subprocess.Popen(
            [sys.executable, "-c", WRITER, str(folder)], stdout=subprocess.PIPE, text=True
        )
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "ready"
        time.sleep(timing.uniform(0, 0.25))
        process.kill()
        # In a virtual environment on Windows, this process only starts the one that writes.
        # The output ends when both are gone.
        process.stdout.read()
        process.wait()
        process.stdout.close()

        store = SnapshotStore(folder / "snapshots")
        repo = EventRepository(folder / "memory.db", store)
        repo.open()
        events = repo.recent(100_000)
        for event in events[:20]:
            data = np.frombuffer(store.open(event.image_path), np.uint8)
            assert cv2.imdecode(data, cv2.IMREAD_COLOR) is not None
        assert all(store.exists(event.image_path) for event in events)

        result = repo.reconcile()
        leftovers += result.files_removed

        assert result.events_removed == 0
        assert set(store.iter_paths()) == {event.image_path for event in events}
        repo.close()
    return len(events), leftovers


def test_twenty_kills_while_saving_leave_a_consistent_store(tmp_path: Path) -> None:
    folders = [tmp_path / name for name in ("a", "b", "c", "d")]

    with ThreadPoolExecutor(len(folders)) as pool:
        results = list(pool.map(kill_repeatedly, folders))

    assert all(saved > 0 for saved, _ in results), "nothing was saved, so nothing was tested"
