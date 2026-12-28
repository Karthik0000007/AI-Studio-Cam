"""Turns a short recording into text, on this computer. An optional part of the app.

Recordings exist only in memory. Neither they nor the text are written to a file or a log.
"""

import re
import threading
from collections.abc import Callable, Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ai_studio_cam.domain.errors import ModelMissing, VoiceNotInstalled
from ai_studio_cam.domain.types import ComponentState
from ai_studio_cam.runtime.component import Component, error_code

type Language = Literal["en", "ja"]
type Samples = NDArray[np.float32]
"""One channel with ``SAMPLE_RATE`` values per second, from -1 to 1."""
type Recognise = Callable[[Samples], str]

SAMPLE_RATE = 16_000
MAX_SECONDS = 10
IDLE_S = 60.0
THREADS = 4
MODELS: Mapping[Language, tuple[str, ...]] = {
    "en": ("whisper_encoder", "whisper_decoder", "whisper_tokens"),
    "ja": ("reazon_encoder", "reazon_decoder", "reazon_joiner", "reazon_tokens"),
}

_SHORTEST_S = 0.2
_PART_S = 0.1
_BEFORE_S, _AFTER_S = 0.3, 0.5
_QUIET = 0.005
"""Speech in a quiet voice is about ten times as loud as this."""
# Whisper describes other sounds, such as "(buzzing)" or "[BLANK_AUDIO]".
_SOUND = re.compile(r"\([^)]*\)?|\[[^\]]*\]?")


def load_recogniser(language: Language, model: Callable[[str], Path]) -> Recognise:
    import sherpa_onnx

    files = [str(model(model_id)) for model_id in MODELS[language]]
    if language == "en":
        encoder, decoder, tokens = files
        recogniser = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=encoder, decoder=decoder, tokens=tokens, num_threads=THREADS
        )
    else:
        encoder, decoder, joiner, tokens = files
        recogniser = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=encoder, decoder=decoder, joiner=joiner, tokens=tokens, num_threads=THREADS
        )

    def recognise(samples: Samples) -> str:
        stream = recogniser.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        recogniser.decode_stream(stream)
        return str(stream.result.text)

    return recognise


class Voice(Component):
    def __init__(
        self,
        model: Callable[[str], Path],
        *,
        load: Callable[[Language, Callable[[str], Path]], Recognise] = load_recogniser,
        is_installed: Callable[[], bool] = lambda: find_spec("sherpa_onnx") is not None,
        idle_s: float = IDLE_S,
    ) -> None:
        super().__init__("voice")
        self._model = model
        self._load = load
        self._is_installed = is_installed
        self._idle_s = idle_s
        self._lock = threading.Lock()
        # Only one language, because each needs more than 200 MB.
        self._loaded: tuple[Language, Recognise] | None = None
        self._timer: threading.Timer | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    def on_start(self) -> None:
        """Check that everything is there. The models are loaded when someone speaks."""
        problem = None
        if not self._is_installed():
            problem = "optional, to install it run: uv sync --extra voice"
        else:
            try:
                for model_ids in MODELS.values():
                    for model_id in model_ids:
                        self._model(model_id)
            except ModelMissing:
                problem = "optional, to download the models run: aisc models fetch --voice"
        if problem is not None:
            self.set_status(ComponentState.DISABLED, VoiceNotInstalled.code, problem)

    def on_stop(self) -> None:
        with self._lock:
            self._unload()

    def transcribe(self, samples: Samples, language: Language) -> str:
        """Return what was said, or an empty text if nothing was."""
        status = self.status()
        if status.state is not ComponentState.READY:
            raise VoiceNotInstalled(status.detail or "voice is not running")
        samples = samples[: MAX_SECONDS * SAMPLE_RATE]
        speech = _speech(samples)
        # Without audio, the library would end the whole process. In silence, it invents words.
        if not len(speech):
            return ""
        if language == "ja":
            # With silence after it, this model leaves out the end of a sentence.
            # The English one adds silence itself, and mishears more if it is removed.
            samples = speech
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            try:
                text = self._recogniser(language)(samples)
            finally:
                self._timer = threading.Timer(self._idle_s, self._unload_if_idle)
                self._timer.daemon = True
                self._timer.start()
        return _SOUND.sub("", text).strip()

    def _recogniser(self, language: Language) -> Recognise:
        if self._loaded is None or self._loaded[0] != language:
            self._loaded = None
            try:
                self._loaded = language, self._load(language, self._model)
            except Exception as error:
                self.set_status(ComponentState.FAILED, error_code(error), str(error))
                raise
        return self._loaded[1]

    def _unload_if_idle(self) -> None:
        with self._lock:
            # Someone may have spoken while this was waiting for the lock.
            if self._timer is threading.current_thread():
                self._unload()

    def _unload(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = self._loaded = None


def _speech(samples: Samples) -> Samples:
    """Return the part in which someone speaks, with a short margin. It can be empty."""
    size = int(_PART_S * SAMPLE_RATE)
    parts = samples[: len(samples) // size * size].reshape(-1, size)
    loud = np.flatnonzero(np.sqrt((parts**2).mean(axis=1)) >= _QUIET)
    if len(samples) < _SHORTEST_S * SAMPLE_RATE or not len(loud):
        return samples[:0]
    start = int(loud[0]) * size - int(_BEFORE_S * SAMPLE_RATE)
    end = (int(loud[-1]) + 1) * size + int(_AFTER_S * SAMPLE_RATE)
    return samples[max(0, start) : end]
