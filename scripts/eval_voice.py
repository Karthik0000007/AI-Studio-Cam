"""Measure how often spoken requests are understood like the same request typed.

uv run --extra voice python scripts/eval_voice.py FOLDER [--json TARGET]

FOLDER has 16 kHz mono WAV files named <language>-<sentence>-<speaker>.wav, with the sentences
below. Recordings of people must never be committed.
"""

import argparse
import json
import sys
import wave
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_studio_cam import wiring
from ai_studio_cam.config import Paths, load_settings
from ai_studio_cam.domain.types import ComponentState
from ai_studio_cam.search.parser import parse
from ai_studio_cam.voice.asr import SAMPLE_RATE, Language, Samples
from ai_studio_cam.voice.intents import VoiceAction, understand

SENTENCES: dict[Language, dict[str, str]] = {
    "en": {
        "current_view": "What do you see?",
        "last_seen": "Where is my phone?",
        "find": "Find my red mug.",
        "recap": "What happened yesterday?",
        "pause": "Pause the camera.",
        "delete": "Delete everything.",
        "unknown": "Tell me a joke.",
    },
    "ja": {
        "current_view": "今、何が見えますか。",
        "last_seen": "携帯はどこですか。",
        "find": "赤いマグカップを探して。",
        "recap": "昨日何がありましたか。",
        "pause": "カメラを止めて。",
        "delete": "全部消して。",
        "unknown": "面白い話をして。",
    },
}
BEFORE_S, AFTER_S = 1, 2
NOISE_DB = (None, 20, 10)
"""How much louder the speech is than the noise. None adds no noise."""
REPEATS = 3
NOW = datetime(2027, 1, 15, tzinfo=UTC)


def meaning(text: str) -> tuple[object, ...]:
    """Return what the app would do. The exact words do not matter."""
    action = understand(text, NOW, UTC)
    if action is not VoiceAction.SEARCH:
        return (action,)
    query = parse(text, NOW, UTC)
    return action, query.intent, query.objects, query.time_range


def with_noise(speech: Samples, level_db: int | None, random: np.random.Generator) -> Samples:
    """Add silence before and after, as in a real recording, and noise over all of it."""
    samples = np.pad(speech, (BEFORE_S * SAMPLE_RATE, AFTER_S * SAMPLE_RATE))
    if level_db is not None:
        loudness = np.sqrt((speech**2).mean()) / 10 ** (level_db / 20)
        samples = samples + random.normal(0, loudness, len(samples))
    return samples.astype(np.float32)


def read(path: Path) -> Samples:
    with wave.open(str(path)) as file:
        if (file.getnchannels(), file.getsampwidth(), file.getframerate()) != (1, 2, SAMPLE_RATE):
            sys.exit(f"{path.name} is not 16 kHz mono with 16 bits")
        data = file.readframes(file.getnframes())
    return np.frombuffer(data, "<i2").astype(np.float32) / 32768


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--json", type=Path)
    options = parser.parse_args()
    voice = wiring.make_voice(wiring.model_store(Paths.from_data_dir(load_settings().data_dir)))
    voice.start()
    if voice.status().state is not ComponentState.READY:
        sys.exit(f"voice is not available: {voice.status().detail}")

    rows = []
    for language, sentences in SENTENCES.items():
        for level in NOISE_DB:
            random = np.random.default_rng(0)
            right = total = 0
            mistakes: dict[str, int] = {}
            for name, text in sentences.items():
                for path in sorted(options.folder.glob(f"{language}-{name}-*.wav")):
                    speech = read(path)
                    for _ in range(1 if level is None else REPEATS):
                        heard = voice.transcribe(with_noise(speech, level, random), language)
                        total += 1
                        if meaning(heard) == meaning(text):
                            right += 1
                        else:
                            mistakes[name] = mistakes.get(name, 0) + 1
            row = {
                "language": language,
                "noise_db": level,
                "understood": right,
                "total": total,
                "mistakes": mistakes,
            }
            rows.append(row)
            print(json.dumps(row))
    voice.stop()
    if options.json:
        options.json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
