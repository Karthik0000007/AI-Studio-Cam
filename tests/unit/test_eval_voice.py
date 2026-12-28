import eval_voice
import numpy as np
import pytest


def test_every_expected_sentence_is_understood_when_typed() -> None:
    actions = {
        language: {name: eval_voice.meaning(text)[0] for name, text in sentences.items()}
        for language, sentences in eval_voice.SENTENCES.items()
    }

    assert actions["en"] == actions["ja"]
    assert actions["en"] == {
        "current_view": "search",
        "last_seen": "search",
        "find": "search",
        "recap": "search",
        "pause": "pause_camera",
        "delete": "confirm_delete_all",
        "unknown": "unknown",
    }


def test_different_words_with_the_same_meaning_count_as_right() -> None:
    assert eval_voice.meaning("昨日何がありましたか") == eval_voice.meaning("きのう何があった")
    assert eval_voice.meaning("Find my cup.") != eval_voice.meaning("Find my phone.")


def test_noise_has_the_requested_level() -> None:
    speech = (np.sin(np.arange(16_000) / 10) * 0.1).astype(np.float32)

    noisy = eval_voice.with_noise(speech, 20, np.random.default_rng(0))

    noise = noisy[: eval_voice.BEFORE_S * 16_000]
    level = 20 * np.log10(np.sqrt((speech**2).mean()) / np.sqrt((noise**2).mean()))
    assert level == pytest.approx(20, abs=0.5)
    assert noisy.dtype == np.float32
