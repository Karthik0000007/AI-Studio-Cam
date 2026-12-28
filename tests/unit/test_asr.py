import threading
from pathlib import Path

import numpy as np
import pytest
from fakes import wait_until

from ai_studio_cam.domain.errors import ModelCorrupt, ModelMissing, VoiceNotInstalled
from ai_studio_cam.domain.types import ComponentState
from ai_studio_cam.voice.asr import MAX_SECONDS, SAMPLE_RATE, Language, Samples, Voice

SPEECH = (np.sin(np.arange(SAMPLE_RATE) / 10) * 0.1).astype(np.float32)


class FakeLoader:
    def __init__(self, text: str = "Where is my phone?") -> None:
        self.text = text
        self.loaded: list[Language] = []
        self.heard: list[Samples] = []

    def __call__(self, language: Language, model: object) -> object:
        self.loaded.append(language)

        def recognise(samples: Samples) -> str:
            self.heard.append(samples)
            return self.text

        return recognise


def make(loader: FakeLoader | None = None, **options: object) -> Voice:
    options = {"model": lambda model_id: Path(model_id), "is_installed": lambda: True} | options
    voice = Voice(load=loader or FakeLoader(), **options)  # type: ignore[arg-type]
    voice.start()
    return voice


def test_nothing_is_loaded_until_someone_speaks() -> None:
    loader = FakeLoader()
    voice = make(loader)
    assert (voice.status().state, loader.loaded) == (ComponentState.READY, [])

    assert voice.transcribe(SPEECH, "en") == "Where is my phone?"
    assert voice.transcribe(SPEECH, "en") == "Where is my phone?"

    assert loader.loaded == ["en"]
    voice.stop()


def test_only_one_language_is_kept_in_memory() -> None:
    loader = FakeLoader()
    voice = make(loader)

    for language in ("en", "ja", "en"):
        voice.transcribe(SPEECH, language)  # type: ignore[arg-type]

    assert loader.loaded == ["en", "ja", "en"]
    voice.stop()


def test_models_are_unloaded_when_nobody_speaks() -> None:
    loader = FakeLoader()
    voice = make(loader, idle_s=0.05)
    voice.transcribe(SPEECH, "en")
    assert voice.is_loaded

    wait_until(lambda: not voice.is_loaded)

    assert voice.transcribe(SPEECH, "en")
    assert loader.loaded == ["en", "en"]
    voice.stop()
    assert not voice.is_loaded


def test_without_the_extra_voice_is_disabled() -> None:
    voice = make(is_installed=lambda: False)

    status = voice.status()
    assert (status.state, status.code) == (ComponentState.DISABLED, "voice_not_installed")
    assert "uv sync --extra voice" in (status.detail or "")
    with pytest.raises(VoiceNotInstalled):
        voice.transcribe(SPEECH, "en")


def test_without_the_models_voice_is_disabled() -> None:
    def missing(model_id: str) -> Path:
        raise ModelMissing(model_id)

    voice = make(model=missing)

    status = voice.status()
    assert (status.state, status.code) == (ComponentState.DISABLED, "voice_not_installed")
    assert "aisc models fetch --voice" in (status.detail or "")


def test_a_damaged_model_is_a_failure() -> None:
    def damaged(model_id: str) -> Path:
        raise ModelCorrupt(model_id)

    status = make(model=damaged).status()

    assert (status.state, status.code) == (ComponentState.FAILED, "model_corrupt")


@pytest.mark.parametrize(
    "samples",
    [
        np.zeros(0, np.float32),
        SPEECH[:100],
        np.zeros(SAMPLE_RATE, np.float32),
        np.random.default_rng(0).normal(0, 0.001, SAMPLE_RATE).astype(np.float32),
    ],
    ids=["empty", "very short", "silence", "quiet noise"],
)
def test_without_speech_the_model_is_not_asked(samples: Samples) -> None:
    """The library ends the whole process when it gets no audio, and invents words in silence."""
    loader = FakeLoader()
    voice = make(loader)

    assert voice.transcribe(samples, "en") == ""

    assert loader.heard == []
    voice.stop()


@pytest.mark.parametrize(("language", "seconds"), [("ja", 1.8), ("en", 7)])
def test_silence_is_removed_for_the_model_that_needs_it(language: Language, seconds: float) -> None:
    """The Japanese model leaves out the end of a sentence if there is silence after it."""
    loader = FakeLoader()
    voice = make(loader)
    silence = np.zeros(3 * SAMPLE_RATE, np.float32)

    voice.transcribe(np.concatenate([silence, SPEECH, silence]), language)

    heard = loader.heard[0]
    assert len(heard) == pytest.approx(seconds * SAMPLE_RATE, abs=0.2 * SAMPLE_RATE)
    assert (heard**2).sum() == pytest.approx((SPEECH**2).sum(), rel=0.01)
    voice.stop()


def test_a_long_recording_is_cut() -> None:
    loader = FakeLoader()
    voice = make(loader)

    voice.transcribe(np.tile(SPEECH, MAX_SECONDS + 5), "ja")

    assert len(loader.heard[0]) == MAX_SECONDS * SAMPLE_RATE
    voice.stop()


@pytest.mark.parametrize(
    ("raw", "text"),
    [("(buzzing)", ""), ("[", ""), ("[BLANK_AUDIO]", ""), (" Find my cup. ", "Find my cup.")],
)
def test_descriptions_of_sounds_are_not_words(raw: str, text: str) -> None:
    voice = make(FakeLoader(raw))

    assert voice.transcribe(SPEECH, "en") == text
    voice.stop()


def test_two_requests_share_one_model() -> None:
    loader = FakeLoader()
    voice = make(loader)
    threads = [threading.Thread(target=voice.transcribe, args=(SPEECH, "en")) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert (loader.loaded, len(loader.heard)) == (["en"], 4)
    voice.stop()


def test_transcripts_are_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    voice = make(FakeLoader("my secret question"))

    voice.transcribe(SPEECH, "en")
    voice.stop()

    assert "secret" not in caplog.text
