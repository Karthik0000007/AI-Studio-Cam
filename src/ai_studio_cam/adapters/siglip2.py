"""SigLIP2 image and text embeddings on ONNX Runtime."""

import cv2
import numpy as np
from numpy.typing import NDArray

from ai_studio_cam.adapters.onnx_clip import OnnxClipEncoder
from ai_studio_cam.domain.types import Image

IMAGE_SIZE = 224
# The model was trained on lowercase text, padded on the right to exactly 64 tokens.
TEXT_LENGTH = 64
PAD_ID = 0
EOS_ID = 1


def prepare_image(image: Image) -> NDArray[np.float32]:
    """BGR bytes to RGB from -1 to 1. The model expects the whole image squeezed to a square."""
    resized = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    return (rgb / 127.5 - 1).transpose(2, 0, 1)[None]


class Siglip2Encoder(OnnxClipEncoder):
    id = "siglip2-base-patch16-224-fp16-int8"
    output = "pooler_output"
    prepare_image = staticmethod(prepare_image)

    def tokens(self, text: str) -> NDArray[np.int64]:
        ids = [*self._pieces(text)[: TEXT_LENGTH - 1], EOS_ID]
        return np.array([ids + [PAD_ID] * (TEXT_LENGTH - len(ids))], np.int64)
