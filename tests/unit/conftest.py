from pathlib import Path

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
