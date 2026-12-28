import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fakes import wait_until
from studio_kit import Kit

from ai_studio_cam.domain.errors import CameraUnavailable, InvalidSetting
from ai_studio_cam.domain.types import ComponentState, EventReason
from ai_studio_cam.runtime.studio import SessionState


@pytest.fixture
def kit(tmp_path: Path) -> Iterator[Kit]:
    result = Kit(tmp_path)
    result.studio.start()
    yield result
    result.studio.stop()


def test_camera_is_off_until_the_session_starts(kit: Kit) -> None:
    assert kit.studio.session is SessionState.STOPPED
    assert kit.source.opens == 0
    assert kit.studio.view() is None
    with pytest.raises(CameraUnavailable):
        kit.studio.snapshot()


def test_session_can_pause_resume_and_stop(kit: Kit) -> None:
    kit.run_camera()
    assert kit.studio.session is SessionState.RUNNING

    kit.studio.pause_session()
    assert kit.studio.session is SessionState.PAUSED
    assert not kit.source.is_open
    assert kit.studio.view() is None

    kit.run_camera()
    kit.studio.stop_session()
    assert kit.studio.session is SessionState.STOPPED
    assert not kit.source.is_open
    assert kit.studio.view() is None

    kit.run_camera()


def test_preferences_survive_a_restart(kit: Kit, tmp_path: Path) -> None:
    kit.studio.change_settings({"memory_enabled": False, "locale": "ja", "retention_days": 30})
    kit.studio.stop()

    again = Kit(tmp_path)
    again.studio.start()

    try:
        settings = again.studio.settings
        assert (settings.memory_enabled, settings.locale, settings.retention_days) == (
            False,
            "ja",
            30,
        )
        assert not again.memory.enabled
    finally:
        again.studio.stop()


def test_saved_retention_is_known_before_old_memories_are_removed(kit: Kit, tmp_path: Path) -> None:
    kit.studio.change_settings({"retention_days": 30})
    kit.studio.stop()
    kit.repo.open()
    kit.repo.add(
        np.zeros((4, 4, 3), np.uint8),
        captured_at=datetime.now(UTC) - timedelta(days=20),
        reason=EventReason.MANUAL,
        faces_masked=0,
        detector_id="fake",
        detections=[],
    )
    kit.repo.close()

    again = Kit(tmp_path)
    again.studio.start()

    try:
        assert again.repo.count() == 1
        again.studio.change_settings({"retention_days": 7})
        assert again.repo.count() == 0
    finally:
        again.studio.stop()


@pytest.mark.parametrize(
    "change", [{"retention_days": 0}, {"timezone": "Mars/Base"}, {"locale": "fr"}]
)
def test_invalid_preference_changes_nothing(kit: Kit, change: dict[str, object]) -> None:
    before = kit.studio.settings

    with pytest.raises(InvalidSetting):
        kit.studio.change_settings(change)

    assert kit.studio.settings == before
    assert kit.repo.saved_settings() == {}


def test_masking_can_be_switched_while_running(kit: Kit) -> None:
    kit.run_camera()
    assert kit.studio.snapshot().faces_masked == 1

    kit.studio.change_settings({"face_masking": False})

    assert kit.studio.snapshot().faces_masked == 0


def test_damaged_database_does_not_stop_the_camera(tmp_path: Path) -> None:
    (tmp_path / "memory.db").write_bytes(b"not a database" * 100)
    kit = Kit(tmp_path)
    kit.studio.start()

    try:
        kit.run_camera()
        statuses = {status.name: status for status in kit.studio.statuses()}
        assert statuses["memory"].state is ComponentState.FAILED
        assert statuses["memory"].code == "storage_damaged"
        assert statuses["camera"].state is ComponentState.READY
        assert not kit.studio.is_saving
    finally:
        kit.studio.stop()


def test_saving_is_only_reported_when_it_happens(kit: Kit) -> None:
    assert not kit.studio.is_saving

    kit.run_camera()
    assert kit.studio.is_saving

    kit.studio.change_settings({"memory_enabled": False})
    assert not kit.studio.is_saving


def test_listeners_hear_about_new_results(kit: Kit) -> None:
    heard = threading.Event()
    kit.studio.add_listener(heard.set)

    kit.run_camera()

    assert heard.wait(5)
    kit.studio.remove_listener(heard.set)


def test_connections_of_finished_threads_are_closed(kit: Kit) -> None:
    for _ in range(20):
        thread = threading.Thread(target=kit.repo.count)
        thread.start()
        thread.join()

    wait_until(lambda: kit.repo.open_connections <= 4)
