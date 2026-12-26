"""Finds faces with YuNet and pixelates them. Face positions are not kept."""

import math
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from ai_studio_cam.domain.errors import ModelCorrupt, ModelMissing
from ai_studio_cam.domain.types import Image

# Lower than YuNet's default of 0.9: masking something that is not a face does little harm.
MIN_CONFIDENCE = 0.6
NMS_IOU = 0.3
MAX_FACES = 5000
MARGIN = 0.25
BLOCKS = 8


def pixelate(image: Image, x: float, y: float, width: float, height: float) -> bool:
    """Reduce a box and its margin to 8x8 blocks, in place. Return False if it is outside."""
    if not all(map(math.isfinite, (x, y, width, height))):
        return False
    rows, columns = image.shape[:2]
    left = max(0, math.floor(x - MARGIN * width))
    top = max(0, math.floor(y - MARGIN * height))
    right = min(columns, math.ceil(x + width + MARGIN * width))
    bottom = min(rows, math.ceil(y + height + MARGIN * height))
    if right <= left or bottom <= top:
        return False
    region = image[top:bottom, left:right]
    blocks = cv2.resize(region, (BLOCKS, BLOCKS), interpolation=cv2.INTER_AREA)
    region[:] = cv2.resize(blocks, (right - left, bottom - top), interpolation=cv2.INTER_NEAREST)
    return True


class YunetMasker:
    def __init__(self, model_path: Path | Callable[[], Path]) -> None:
        """``model_path`` may be a function, so that a checksum is verified on loading."""
        self._model_path = model_path
        self._detector: cv2.FaceDetectorYN | None = None

    def load(self) -> None:
        path = self._model_path if isinstance(self._model_path, Path) else self._model_path()
        if not path.is_file():
            raise ModelMissing(f"there is no model file at {path}")
        # OpenCV cannot open every path on Windows, for example one with a Japanese user
        # name, so it gets the content of the file.
        model = np.frombuffer(path.read_bytes(), np.uint8)
        try:
            self._detector = cv2.FaceDetectorYN.create(
                "onnx", model, np.empty(0, np.uint8), (320, 320), MIN_CONFIDENCE, NMS_IOU, MAX_FACES
            )
        except cv2.error as error:
            raise ModelCorrupt(f"OpenCV cannot load {path.name}: {error}") from error

    def mask(self, image: Image) -> tuple[Image, int]:
        if self._detector is None:
            raise RuntimeError("load() must be called before mask()")
        height, width = image.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(image)
        masked = image.copy()
        if faces is None:
            return masked, 0
        return masked, sum(pixelate(masked, *face[:4].tolist()) for face in faces)
