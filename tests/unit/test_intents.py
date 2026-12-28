from datetime import UTC, datetime

import pytest

from ai_studio_cam.search.parser import Intent, parse
from ai_studio_cam.voice.intents import VoiceAction, understand

NOW = datetime(2027, 1, 15, tzinfo=UTC)


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("What do you see?", Intent.CURRENT_VIEW),
        ("Where is my phone?", Intent.LAST_SEEN),
        ("Where are my keys?", Intent.LAST_SEEN),
        ("Find my red mug.", Intent.FIND),
        ("Show me a sunny beach.", Intent.FIND),
        ("a cup on the table", Intent.FIND),
        ("Yesterday.", Intent.FIND),
        ("What happened yesterday?", Intent.RECAP),
        ("なにがみえますか", Intent.CURRENT_VIEW),
        ("携帯はどこですか", Intent.LAST_SEEN),
        ("赤いマグカップを探して", Intent.FIND),
        ("青いノートを見せて", Intent.FIND),
        ("きのう何がありましたか", Intent.RECAP),
    ],
)
def test_questions_are_understood_like_typed_text(text: str, intent: Intent) -> None:
    assert understand(text, NOW, UTC) is VoiceAction.SEARCH
    assert parse(text, NOW, UTC).intent is intent


@pytest.mark.parametrize(
    "text",
    [
        "Pause the camera.",
        "pause the camera",
        "Please pause the camera.",
        "Stop the camera",
        "Turn off the camera.",
        "Turn the camera off.",
        "カメラを止めて",
        "カメラを止めてください。",
        "カメラとめて",
        "カメラを一時停止して",
        "カメラを切って",
    ],
)
def test_the_camera_can_be_paused(text: str) -> None:
    assert understand(text, NOW, UTC) is VoiceAction.PAUSE_CAMERA


@pytest.mark.parametrize(
    "text", ["Don't pause the camera.", "カメラを止めないで", "Start the camera.", "カメラをつけて"]
)
def test_the_camera_is_only_paused_when_asked(text: str) -> None:
    assert understand(text, NOW, UTC) is VoiceAction.UNKNOWN


@pytest.mark.parametrize(
    "text",
    [
        "Delete everything.",
        "Please delete everything",
        "Delete all my memories.",
        "Erase all pictures.",
        "全部消して",
        "ぜんぶけして",
        "すべて削除してください。",
        "全ての記憶を消して",
        "写真を全部消して",
    ],
)
def test_deleting_everything_only_opens_the_confirmation(text: str) -> None:
    assert understand(text, NOW, UTC) is VoiceAction.CONFIRM_DELETE_ALL


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Tell me a joke.",
        "面白い話をして",
        "フッ",
        "Thank you.",
        "Delete the picture of my cup.",
        "Don't delete everything.",
        "カップの写真を消して",
        "全部消さないで",
        "Turn off the light.",
        "電気を消して",
    ],
)
def test_anything_else_is_unknown(text: str) -> None:
    """Above all, a request to delete something must not turn into a search for it."""
    assert understand(text, NOW, UTC) is VoiceAction.UNKNOWN
