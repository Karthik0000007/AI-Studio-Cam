"""YOLOX object detection on ONNX Runtime."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from ai_studio_cam.domain.errors import ModelCorrupt, ModelMissing, ProviderUnavailable
from ai_studio_cam.domain.types import BBox, Detection, Image

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
INPUT_SIZES = {"yolox_s": 640, "yolox_tiny": 416}
STRIDES = (8, 16, 32)

# fmt: off
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)
# fmt: on


def choose_providers(provider: str, available: Sequence[str]) -> list[str]:
    if provider == "cpu" or (provider == "auto" and CUDA not in available):
        return [CPU]
    if CUDA not in available:
        raise ProviderUnavailable("CUDA was requested, but this ONNX Runtime does not have it")
    return [CUDA, CPU]


def letterbox(image: Image, size: int) -> tuple[NDArray[np.float32], float]:
    """Fit the image into the top-left corner. YOLOX wants raw BGR values from 0 to 255."""
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    scaled = (max(1, int(width * ratio)), max(1, int(height * ratio)))
    padded = np.full((size, size, 3), 114, np.uint8)
    padded[: scaled[1], : scaled[0]] = cv2.resize(image, scaled, interpolation=cv2.INTER_LINEAR)
    return padded.transpose(2, 0, 1)[None].astype(np.float32), ratio


def decode(
    output: NDArray[np.float32], size: int
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Turn raw output into x, y, width, height in input pixels, and a score per class."""
    grids, strides = [], []
    for stride in STRIDES:
        cells = size // stride
        y, x = np.mgrid[:cells, :cells]
        grids.append(np.stack([x.ravel(), y.ravel()], 1))
        strides.append(np.full((cells * cells, 1), stride))
    grid = np.concatenate(grids).astype(np.float32)
    stride_per_cell = np.concatenate(strides).astype(np.float32)

    centre = (output[:, :2] + grid) * stride_per_cell
    extent = np.exp(output[:, 2:4]) * stride_per_cell
    return np.concatenate([centre - extent / 2, extent], 1), output[:, 4:5] * output[:, 5:]


class YoloxDetector:
    def __init__(
        self,
        model_path: Path | Callable[[], Path],
        input_size: int,
        confidence: float,
        nms_iou: float,
        provider: str,
        *,
        detector_id: str | None = None,
    ) -> None:
        """``model_path`` may be a function, so that a checksum is verified on loading."""
        self._model_path = model_path
        self._input_size = input_size
        self._confidence = confidence
        self._nms_iou = nms_iou
        self._provider = provider
        self._id = detector_id or (model_path.stem if isinstance(model_path, Path) else "yolox")
        self._session: Any = None
        self._input_name = ""

    @property
    def id(self) -> str:
        return self._id

    def load(self) -> None:
        path = self._model_path if isinstance(self._model_path, Path) else self._model_path()
        if not path.is_file():
            raise ModelMissing(f"there is no model file at {path}")
        providers = choose_providers(self._provider, ort.get_available_providers())
        try:
            self._session = ort.InferenceSession(str(path), providers=providers)
        except Exception as error:  # ONNX Runtime has no public base class for its errors
            raise ModelCorrupt(f"ONNX Runtime cannot load {path.name}: {error}") from error
        self._input_name = self._session.get_inputs()[0].name

    def detect(self, image: Image) -> list[Detection]:
        if self._session is None:
            raise RuntimeError("load() must be called before detect()")
        tensor, ratio = letterbox(image, self._input_size)
        output = self._session.run(None, {self._input_name: tensor})[0][0]
        boxes, class_scores = decode(output, self._input_size)
        class_ids = class_scores.argmax(1)
        scores = class_scores[np.arange(len(class_ids)), class_ids]
        candidates = np.flatnonzero(scores >= self._confidence)
        if len(candidates) == 0:
            return []
        boxes, scores, class_ids = (
            boxes[candidates] / ratio,
            scores[candidates],
            class_ids[candidates],
        )
        kept = cv2.dnn.NMSBoxesBatched(
            boxes.tolist(), scores.tolist(), class_ids.tolist(), self._confidence, self._nms_iou
        )
        height, width = image.shape[:2]
        found = []
        for index in np.asarray(kept, int).ravel():
            x, y, w, h = boxes[index].tolist()
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(width), x + w), min(float(height), y + h)
            if x2 > x1 and y2 > y1:
                class_id = int(class_ids[index])
                confidence = min(1.0, float(scores[index]))
                name = COCO_CLASSES[class_id]
                found.append(Detection(class_id, name, confidence, BBox(x1, y1, x2, y2)))
        return found

    def close(self) -> None:
        self._session = None
