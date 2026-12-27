"""What encoders with one ONNX file for images and one for text have in common."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import onnxruntime as ort
import sentencepiece
from numpy.typing import NDArray

from ai_studio_cam.domain.errors import ModelCorrupt, ModelMissing
from ai_studio_cam.domain.ports import Vector
from ai_studio_cam.domain.types import Image

type ModelPath = Path | Callable[[], Path]


class OnnxClipEncoder(ABC):
    id: ClassVar[str]
    output: ClassVar[str]

    def __init__(self, vision: ModelPath, text: ModelPath, tokenizer: ModelPath) -> None:
        """Each path may be a function, so that a checksum is verified on loading."""
        self._paths = (vision, text, tokenizer)
        self._vision: Any = None
        self._text: Any = None
        self._tokenizer: Any = None

    @staticmethod
    @abstractmethod
    def prepare_image(image: Image) -> NDArray[np.float32]: ...

    @abstractmethod
    def tokens(self, text: str) -> NDArray[np.int64]: ...

    @property
    def dim(self) -> int:
        outputs = {output.name: output for output in self._loaded(self._vision).get_outputs()}
        return int(outputs[self.output].shape[-1])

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
            raise ModelCorrupt(f"the files of {self.id} cannot be loaded: {error}") from error
        self._vision, self._text, self._tokenizer = vision, text, tokenizer

    def encode_image(self, image: Image) -> Vector:
        return self._run(self._loaded(self._vision), {"pixel_values": self.prepare_image(image)})

    def encode_text(self, text: str) -> Vector:
        return self._run(self._loaded(self._text), {"input_ids": self.tokens(text)})

    def _pieces(self, text: str) -> list[int]:
        return list(self._loaded(self._tokenizer).encode(text.lower()))

    def _run(self, session: Any, inputs: dict[str, NDArray[Any]]) -> Vector:
        vector = np.asarray(session.run([self.output], inputs)[0][0], np.float32)
        return np.asarray(vector / np.linalg.norm(vector), np.float32)

    @staticmethod
    def _loaded(part: Any) -> Any:
        if part is None:
            raise RuntimeError("load() must be called before encoding")
        return part
