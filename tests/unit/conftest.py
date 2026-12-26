from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_studio_cam.adapters.model_store import ModelStore, load_manifest
from ai_studio_cam.config import Paths, load_settings

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def models() -> ModelStore:
    """The real models. Tests that use this are marked ``model``."""
    return ModelStore(Paths.from_data_dir(load_settings().data_dir).models, load_manifest())


@pytest.fixture
def make_clip(tmp_path: Path) -> Callable[[np.ndarray, int], Path]:
    """Write a video that shows one image for a number of frames."""

    def write(image: np.ndarray, frames: int) -> Path:
        path = tmp_path / "clip.avi"
        height, width = image.shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (width, height))
        assert writer.isOpened()
        for _ in range(frames):
            writer.write(image)
        writer.release()
        return path

    return write
