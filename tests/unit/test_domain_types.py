import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest

from ai_studio_cam.domain import errors
from ai_studio_cam.domain.types import (
    BBox,
    ComponentState,
    ComponentStatus,
    Detection,
    EventReason,
    Frame,
    FrameResult,
    MemoryEvent,
    Sighting,
)

NOW = datetime(2027, 1, 15, tzinfo=UTC)
BOX = BBox(1, 2, 3, 4)


def make_frame(**changes: Any) -> Frame:
    values: dict[str, Any] = {
        "frame_id": 1,
        "image": np.zeros((4, 6, 3), np.uint8),
        "captured_at": NOW,
        "monotonic_s": 1.0,
    }
    return Frame(**(values | changes))


def make_event(**changes: Any) -> MemoryEvent:
    values: dict[str, Any] = {
        "id": "a" * 32,
        "captured_at": NOW,
        "reason": EventReason.MANUAL,
        "image_path": "2027/01/15/a.jpg",
        "width": 6,
        "height": 4,
        "faces_masked": 0,
        "detector_id": "fake",
        "detections": (),
    }
    return MemoryEvent(**(values | changes))


@pytest.mark.parametrize(
    "corners", [(3, 2, 1, 4), (1, 4, 3, 2), (1, 2, 1, 4), (float("nan"), 0, 1, 1)]
)
def test_invalid_bbox_raises(corners: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        BBox(*corners)


@pytest.mark.parametrize("confidence", [1.01, -0.01, float("nan")])
def test_confidence_outside_zero_to_one_raises(confidence: float) -> None:
    with pytest.raises(ValueError):
        Detection(0, "person", confidence, BOX)


def test_confidence_limits_are_accepted() -> None:
    assert Detection(0, "person", 0.0, BOX).confidence == 0.0
    assert Detection(0, "person", 1.0, BOX).confidence == 1.0


@pytest.mark.parametrize(
    "captured_at",
    [datetime(2027, 1, 15), datetime(2027, 1, 15, tzinfo=timezone(timedelta(hours=9)))],
)
def test_times_that_are_not_utc_raise(captured_at: datetime) -> None:
    with pytest.raises(ValueError):
        make_frame(captured_at=captured_at)
    with pytest.raises(ValueError):
        make_event(captured_at=captured_at)
    with pytest.raises(ValueError):
        Sighting("cup", captured_at, NOW, None)
    with pytest.raises(ValueError):
        ComponentStatus("camera", ComponentState.READY, None, None, captured_at)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((4, 6), np.uint8),
        np.zeros((4, 6, 3), np.float32),
        np.zeros((0, 6, 3), np.uint8),
    ],
)
def test_frame_needs_a_bgr_byte_image(image: Any) -> None:
    with pytest.raises(ValueError):
        make_frame(image=image)


def test_event_and_sighting_validate_their_values() -> None:
    with pytest.raises(ValueError):
        make_event(width=0)
    with pytest.raises(ValueError):
        make_event(faces_masked=-1)
    with pytest.raises(ValueError):
        Sighting("cup", NOW, NOW - timedelta(seconds=1), None)


def test_types_are_immutable_and_slotted() -> None:
    with pytest.raises(AttributeError):
        BOX.x1 = 5  # type: ignore[misc]
    assert not hasattr(BOX, "__dict__")


def test_printing_a_result_does_not_print_pixels() -> None:
    result = FrameResult(make_frame(), (), 1.0, "fake")

    assert "array" not in repr(result)


def test_reasons_and_states_match_the_contract() -> None:
    assert {reason.value for reason in EventReason} == {
        "manual",
        "object_appeared",
        "object_removed",
        "scene_changed",
    }
    assert {state.value for state in ComponentState} == {
        "disabled",
        "starting",
        "ready",
        "degraded",
        "failed",
    }


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("CameraUnavailable", "camera_unavailable"),
        ("CameraDisconnected", "camera_disconnected"),
        ("SourceEnded", "source_ended"),
        ("ModelMissing", "model_missing"),
        ("ModelCorrupt", "model_corrupt"),
        ("StorageFull", "storage_full"),
        ("NotFound", "not_found"),
    ],
)
def test_errors_carry_a_stable_code(name: str, code: str) -> None:
    error = getattr(errors, name)("details")

    assert isinstance(error, errors.AiscError)
    assert error.code == code
    assert str(error) == "details"


def test_domain_imports_without_vision_libraries() -> None:
    code = (
        "import sys; sys.modules['cv2'] = None; sys.modules['onnxruntime'] = None; "
        "import ai_studio_cam.domain.types, ai_studio_cam.domain.ports, "
        "ai_studio_cam.domain.errors"
    )

    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
