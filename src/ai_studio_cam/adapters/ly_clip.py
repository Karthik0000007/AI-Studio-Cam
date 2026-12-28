"""LY Corporation's clip-japanese-base-v2 on ONNX Runtime.

There are no ready-made ONNX files. scripts/export_ly_clip.py creates them.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

from ai_studio_cam.adapters.onnx_clip import OnnxClipEncoder
from ai_studio_cam.domain.types import Image

IMAGE_SIZE = 224
MAX_LENGTH = 77
CLS_ID = 4
_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def prepare_image(image: Image) -> NDArray[np.float32]:
    """Fit the whole image into the middle of a black square, unlike SigLIP2."""
    height, width = image.shape[:2]
    scale = IMAGE_SIZE / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    left, top = (IMAGE_SIZE - size[0]) // 2, (IMAGE_SIZE - size[1]) // 2
    square = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    square[top : top + size[1], left : left + size[0]] = resized
    rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    normalised = ((rgb - _MEAN) / _STD).astype(np.float32)
    return normalised.transpose(2, 0, 1)[None]


class LyClipEncoder(OnnxClipEncoder):
    id = "clip-japanese-base-v2-int8"
    output = "embedding"
    prepare_image = staticmethod(prepare_image)

    def tokens(self, text: str) -> NDArray[np.int64]:
        return np.array([[CLS_ID, *self._pieces(text)[: MAX_LENGTH - 1]]], np.int64)
