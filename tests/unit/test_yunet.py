from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_studio_cam.adapters.model_store import ModelStore
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.yunet import YunetMasker, pixelate
from ai_studio_cam.domain.errors import ModelCorrupt, ModelMissing


def test_box_is_grown_by_a_quarter_and_reduced_to_64_blocks() -> None:
    image = np.random.default_rng(0).integers(0, 255, (200, 200, 3), np.uint8)
    original = image.copy()

    assert pixelate(image, 60, 60, 64, 64)

    changed = np.argwhere((image != original).any(2))
    assert changed.min(0).tolist() == [44, 44]
    assert changed.max(0).tolist() == [139, 139]
    assert len(np.unique(image[44:140, 44:140].reshape(-1, 3), axis=0)) <= 64


@pytest.mark.parametrize("box", [(-20, -20, 40, 40), (190, 190, 50, 50)])
def test_face_at_the_edge_is_masked(box: tuple[int, int, int, int]) -> None:
    assert pixelate(np.zeros((200, 200, 3), np.uint8), *box)


@pytest.mark.parametrize("box", [(300, 300, 10, 10), (float("nan"), 0, 10, 10)])
def test_box_outside_the_image_is_ignored(box: tuple[float, float, float, float]) -> None:
    assert not pixelate(np.zeros((200, 200, 3), np.uint8), *box)


def test_missing_and_unreadable_models_raise(tmp_path: Path) -> None:
    with pytest.raises(ModelMissing):
        YunetMasker(tmp_path / "yunet.onnx").load()
    (tmp_path / "yunet.onnx").write_bytes(b"not a model")
    with pytest.raises(ModelCorrupt):
        YunetMasker(tmp_path / "yunet.onnx").load()


@pytest.fixture
def masker(models: ModelStore) -> YunetMasker:
    result = YunetMasker(lambda: models.path("yunet"))
    result.load()
    return result


@pytest.mark.model
def test_no_face_is_left_in_the_saved_file(
    masker: YunetMasker, fixtures: Path, tmp_path: Path
) -> None:
    image = cv2.imread(str(fixtures / "astronaut.png"))
    original = image.copy()

    masked, count = masker.mask(image)
    store = SnapshotStore(tmp_path)
    saved = store.open(store.save("a" * 32, datetime.now(UTC), masked))
    _, count_after = masker.mask(cv2.imdecode(np.frombuffer(saved, np.uint8), cv2.IMREAD_COLOR))

    assert count == 1
    assert count_after == 0
    assert np.array_equal(image, original)


@pytest.mark.model
def test_image_without_a_face_is_copied_unchanged(masker: YunetMasker) -> None:
    image = np.full((720, 1280, 3), 90, np.uint8)

    masked, count = masker.mask(image)

    assert count == 0
    assert masked is not image
    assert np.array_equal(masked, image)


@pytest.mark.model
@pytest.mark.parametrize("face_height", [20, 60, 200, 400, 600])
def test_far_and_near_faces_are_found(
    masker: YunetMasker, fixtures: Path, face_height: int
) -> None:
    """The range that docs/PRIVACY_DESIGN.md names, at the default size of the camera picture."""
    portrait = cv2.imread(str(fixtures / "astronaut.png"))
    centre_x, centre_y, height = 223, 120, 113  # of the face in the portrait
    scale = face_height / height
    move = np.array([[scale, 0, 640 - scale * centre_x], [0, scale, 360 - scale * centre_y]])
    image = cv2.warpAffine(portrait, move, (1280, 720), flags=cv2.INTER_AREA)

    masked, count = masker.mask(image)

    assert count >= 1
    assert (masked[355:365, 635:645] != image[355:365, 635:645]).any()
