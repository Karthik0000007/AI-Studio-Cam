from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_studio_cam.adapters.model_store import ModelStore
from ai_studio_cam.adapters.siglip2 import (
    EOS_ID,
    PAD_ID,
    TEXT_LENGTH,
    Siglip2Encoder,
    prepare_image,
)
from ai_studio_cam.domain.errors import ModelCorrupt, ModelMissing

NAMES = ("coffee", "astronaut", "chelsea")
QUERIES = (
    ("a cup of coffee", "coffee"),
    ("an astronaut", "astronaut"),
    ("a cat", "chelsea"),
    ("コーヒーカップ", "coffee"),
    ("宇宙飛行士", "astronaut"),
    ("猫", "chelsea"),
)


def test_image_is_rgb_and_scaled_to_minus_one_to_one() -> None:
    image = np.zeros((300, 500, 3), np.uint8)
    image[:] = (0, 0, 255)

    prepared = prepare_image(image)

    assert prepared.shape == (1, 3, 224, 224)
    assert prepared.dtype == np.float32
    assert prepared[0, :, 100, 100].tolist() == [1, -1, -1]


def test_missing_and_unreadable_files_raise(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("vision.onnx", "text.onnx", "tokenizer.model")]
    with pytest.raises(ModelMissing):
        Siglip2Encoder(*paths).load()
    for path in paths:
        path.write_bytes(b"not a model")
    with pytest.raises(ModelCorrupt):
        Siglip2Encoder(*paths).load()


@pytest.fixture(scope="module")
def encoder(models: ModelStore) -> Siglip2Encoder:
    result = Siglip2Encoder(
        models.path("siglip2_vision"), models.path("siglip2_text"), models.path("siglip2_tokenizer")
    )
    result.load()
    return result


@pytest.mark.model
def test_all_queries_rank_the_right_image_first(encoder: Siglip2Encoder, fixtures: Path) -> None:
    images = np.stack(
        [encoder.encode_image(cv2.imread(str(fixtures / f"{name}.png"))) for name in NAMES]
    )

    best = {text: NAMES[int((images @ encoder.encode_text(text)).argmax())] for text, _ in QUERIES}

    assert best == dict(QUERIES)


@pytest.mark.model
def test_vectors_have_the_model_dimension_and_length_one(encoder: Siglip2Encoder) -> None:
    for vector in (
        encoder.encode_text("a cup"),
        encoder.encode_text("word " * 500),
        encoder.encode_text(""),
        encoder.encode_image(np.zeros((720, 1280, 3), np.uint8)),
    ):
        assert vector.shape == (encoder.dim,) == (768,)
        assert vector.dtype == np.float32
        assert np.linalg.norm(vector) == pytest.approx(1, abs=1e-5)


@pytest.mark.model
def test_text_is_lowercased_and_padded_to_the_training_length(encoder: Siglip2Encoder) -> None:
    tokens = encoder.tokens("A Cup")

    assert tokens.shape == (1, TEXT_LENGTH)
    assert tokens.tolist() == encoder.tokens("a cup").tolist()
    assert tokens[0, 2:4].tolist() == [EOS_ID, PAD_ID]
    assert encoder.tokens("word " * 500)[0, -1] == EOS_ID


@pytest.mark.model
def test_control_tags_in_a_query_are_plain_text(encoder: Siglip2Encoder) -> None:
    assert encoder.tokens("<eos> cup")[0, 0] != EOS_ID
