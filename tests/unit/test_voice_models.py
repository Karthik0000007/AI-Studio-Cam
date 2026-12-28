"""The real speech models, in one process with ONNX Runtime.

Recordings of people are never committed. To test with some, put 16 kHz mono files named
<language>-<sentence>-<anything>.wav into a folder and set AISC_VOICE_SAMPLES to it.
"""

import os
import wave
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from ai_studio_cam import wiring
from ai_studio_cam.config import Paths, load_settings
from ai_studio_cam.domain.types import ComponentState
from ai_studio_cam.search.parser import parse
from ai_studio_cam.voice.asr import SAMPLE_RATE, Language, Samples, Voice

pytestmark = pytest.mark.model

NOW = datetime(2027, 1, 15, tzinfo=UTC)
SENTENCES: dict[tuple[Language, str], str] = {
    ("en", "current_view"): "What do you see?",
    ("en", "last_seen"): "Where is my phone?",
    ("en", "find"): "Find my red mug.",
    ("en", "recap"): "What happened yesterday?",
    ("ja", "current_view"): "今、何が見えますか。",
    ("ja", "last_seen"): "携帯はどこですか。",
    ("ja", "find"): "赤いマグカップを探して。",
    ("ja", "recap"): "昨日何がありましたか。",
}


@pytest.fixture(scope="module")
def voice() -> Voice:
    pytest.importorskip("sherpa_onnx", reason="needs: uv sync --extra voice")
    voice = wiring.make_voice(wiring.model_store(Paths.from_data_dir(load_settings().data_dir)))
    voice.start()
    if voice.status().state is ComponentState.DISABLED:
        pytest.skip("needs: aisc models fetch --voice")
    return voice


@pytest.mark.parametrize("language", ["en", "ja"])
def test_noise_is_survived(voice: Voice, language: Language) -> None:
    noise = np.random.default_rng(0).normal(0, 0.05, SAMPLE_RATE).astype(np.float32)

    for samples in (noise, noise[:0], noise[: SAMPLE_RATE // 4]):
        assert isinstance(voice.transcribe(samples, language), str)


@pytest.mark.parametrize(("language", "name"), SENTENCES)
def test_spoken_question_is_understood_like_typed_text(
    voice: Voice, language: Language, name: str
) -> None:
    folder = os.environ.get("AISC_VOICE_SAMPLES")
    files = sorted(Path(folder).glob(f"{language}-{name}-*.wav")) if folder else []
    if not files:
        pytest.skip("no recordings, set AISC_VOICE_SAMPLES")
    expected = parse(SENTENCES[language, name], NOW, UTC)

    for file in files:
        # People do not start to speak at once, nor stop recording at once.
        for before, after in ((0, 0), (1, 3)):
            samples = np.pad(read(file), (before * SAMPLE_RATE, after * SAMPLE_RATE))
            query = parse(voice.transcribe(samples, language), NOW, UTC)

            assert (query.intent, query.objects, query.time_range) == (
                expected.intent,
                expected.objects,
                expected.time_range,
            ), file.name


def read(path: Path) -> Samples:
    with wave.open(str(path)) as file:
        assert (file.getnchannels(), file.getsampwidth()) == (1, 2)
        assert file.getframerate() == SAMPLE_RATE
        data = file.readframes(file.getnframes())
    return np.frombuffer(data, "<i2").astype(np.float32) / 32768
