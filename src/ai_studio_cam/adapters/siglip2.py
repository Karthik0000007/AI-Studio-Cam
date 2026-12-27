"""SigLIP2 image and text embeddings on ONNX Runtime."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import sentencepiece
from numpy.typing import NDArray

from ai_studio_cam.domain.errors import ModelCorrupt, ModelMissing
from ai_studio_cam.domain.ports import Vector
from ai_studio_cam.domain.types import Image

type ModelPath = Path | Callable[[], Path]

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


class Siglip2Encoder:
    id = "siglip2-base-patch16-224-int8"

    def __init__(self, vision: ModelPath, text: ModelPath, tokenizer: ModelPath) -> None:
        """Each path may be a function, so that a checksum is verified on loading."""
        self._paths = (vision, text, tokenizer)
        self._vision: Any = None
        self._text: Any = None
        self._tokenizer: Any = None

    @property
    def dim(self) -> int:
        return int(self._loaded(self._vision).get_outputs()[1].shape[-1])

    def load(self) -> None:
        paths = [path if isinstance(path, Path) else path() for path in self._paths]
        for path in paths:
            if not path.is_file():
                raise ModelMissing(f"there is no model file at {path}")
        try:
            # Read in Python, because a path may contain characters the library cannot open.
            tokenizer = sentencepiece.SentencePieceProcessor(model_proto=paths[2].read_bytes())
            vision, text = (
                ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                for path in paths[:2]
            )
        except Exception as error:  # neither library has a public base class for its errors
            raise ModelCorrupt(f"the SigLIP2 files cannot be loaded: {error}") from error
        self._vision, self._text, self._tokenizer = vision, text, tokenizer

    def encode_image(self, image: Image) -> Vector:
        return self._run(self._loaded(self._vision), {"pixel_values": prepare_image(image)})

    def encode_text(self, text: str) -> Vector:
        return self._run(self._loaded(self._text), {"input_ids": self.tokens(text)})

    def tokens(self, text: str) -> NDArray[np.int64]:
        ids = self._loaded(self._tokenizer).encode(text.lower())[: TEXT_LENGTH - 1]
        ids.append(EOS_ID)
        ids.extend([PAD_ID] * (TEXT_LENGTH - len(ids)))
        return np.array([ids], np.int64)

    @staticmethod
    def _run(session: Any, inputs: dict[str, NDArray[Any]]) -> Vector:
        vector = np.asarray(session.run(["pooler_output"], inputs)[0][0], np.float32)
        return np.asarray(vector / np.linalg.norm(vector), np.float32)

    @staticmethod
    def _loaded(part: Any) -> Any:
        if part is None:
            raise RuntimeError("load() must be called before encoding")
        return part
