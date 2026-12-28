from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_studio_cam.adapters.model_store import ModelStore
from ai_studio_cam.adapters.yolox import (
    YoloxDetector,
    choose_providers,
    decode,
    letterbox,
)
from ai_studio_cam.domain.classes import COCO_CLASSES
from ai_studio_cam.domain.errors import ModelCorrupt, ModelMissing, ProviderUnavailable
from ai_studio_cam.domain.types import BBox


def iou(a: BBox, b: BBox) -> float:
    width = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    height = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    shared = width * height
    areas = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1)
    return shared / (areas - shared)


def test_class_names_are_the_80_coco_classes() -> None:
    assert len(COCO_CLASSES) == len(set(COCO_CLASSES)) == 80
    assert (COCO_CLASSES[0], COCO_CLASSES[41], COCO_CLASSES[67]) == (
        "person",
        "cup",
        "cell phone",
    )


def test_letterbox_keeps_raw_bgr_values_in_the_top_left_corner() -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    image[:] = (10, 20, 250)

    tensor, ratio = letterbox(image, 64)

    assert ratio == pytest.approx(0.32)
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    assert tensor[0, :, 0, 0].tolist() == [10, 20, 250]
    assert tensor[0, :, 31, 63].tolist() == [10, 20, 250]
    assert tensor[0, :, 32, 0].tolist() == [114, 114, 114]


def test_decode_uses_the_grid_with_x_changing_fastest() -> None:
    # A 64-pixel input has 8x8 + 4x4 + 2x2 = 84 cells. Cell 64 + 1*4 + 2 is x=2, y=1, stride 16.
    output = np.zeros((84, 85), np.float32)
    output[70, :4] = (0.5, 0.25, np.log(2), np.log(1))
    output[70, 4] = 0.8
    output[70, 5 + 41] = 0.5

    boxes, scores = decode(output, 64)

    assert boxes[70].tolist() == pytest.approx([(2.5 * 16) - 16, (1.25 * 16) - 8, 32, 16])
    assert scores[70, 41] == pytest.approx(0.4)


def test_provider_choice() -> None:
    both = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    cpu = ["CPUExecutionProvider"]

    assert choose_providers("auto", both) == both
    assert choose_providers("auto", cpu) == cpu
    assert choose_providers("cpu", both) == cpu
    assert choose_providers("cuda", both) == both
    with pytest.raises(ProviderUnavailable):
        choose_providers("cuda", cpu)


def test_missing_model_raises(tmp_path: Path) -> None:
    detector = YoloxDetector(tmp_path / "yolox_s.onnx", 640, 0.35, 0.45, "cpu")

    with pytest.raises(ModelMissing):
        detector.load()


def test_unreadable_model_raises(tmp_path: Path) -> None:
    path = tmp_path / "yolox_s.onnx"
    path.write_bytes(b"not a model")

    with pytest.raises(ModelCorrupt):
        YoloxDetector(path, 640, 0.35, 0.45, "cpu").load()


def test_model_path_can_be_looked_up_when_loading() -> None:
    def locate() -> Path:
        raise ModelCorrupt("wrong checksum")

    detector = YoloxDetector(locate, 640, 0.35, 0.45, "cpu", detector_id="yolox_s")

    assert detector.id == "yolox_s"
    with pytest.raises(ModelCorrupt):
        detector.load()


@pytest.fixture(scope="module")
def yolox_s(models: ModelStore) -> YoloxDetector:
    detector = YoloxDetector(models.path("yolox_s"), 640, 0.35, 0.45, "auto")
    detector.load()
    return detector


@pytest.mark.model
def test_cup_on_a_table_is_found(yolox_s: YoloxDetector, fixtures: Path) -> None:
    found = yolox_s.detect(cv2.imread(str(fixtures / "coffee.png")))

    cup = max((d for d in found if d.class_name == "cup"), key=lambda d: d.confidence)
    assert cup.confidence >= 0.85
    assert iou(cup.bbox, BBox(163, 19, 163 + 256, 19 + 257)) >= 0.9
    assert "dining table" in {d.class_name for d in found}
    assert cup.class_id == 41
    assert yolox_s.id == "yolox_s"


@pytest.mark.model
def test_blank_frame_has_no_detections(yolox_s: YoloxDetector) -> None:
    assert yolox_s.detect(np.zeros((720, 1280, 3), np.uint8)) == []


@pytest.mark.model
def test_boxes_stay_inside_a_large_frame(yolox_s: YoloxDetector, fixtures: Path) -> None:
    image = cv2.resize(cv2.imread(str(fixtures / "coffee.png")), (1920, 1080))

    found = yolox_s.detect(image)

    assert found
    for box in (d.bbox for d in found):
        assert 0 <= box.x1 < box.x2 <= 1920
        assert 0 <= box.y1 < box.y2 <= 1080


@pytest.mark.model
def test_tiny_model_finds_the_cup(models: ModelStore, fixtures: Path) -> None:
    detector = YoloxDetector(models.path("yolox_tiny"), 416, 0.35, 0.45, "cpu")
    detector.load()

    found = detector.detect(cv2.imread(str(fixtures / "coffee.png")))

    assert "cup" in {d.class_name for d in found}
