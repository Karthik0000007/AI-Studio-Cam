"""The web app is a separate build, so nothing else notices when the two drift apart."""

import json
from pathlib import Path

import openapi
import pytest

from ai_studio_cam.domain import errors
from ai_studio_cam.domain.classes import COCO_CLASSES
from ai_studio_cam.domain.types import ComponentState, EventReason
from ai_studio_cam.search.service import AnswerCode, MatchType

LOCALES = Path(__file__).resolve().parents[2] / "web" / "locales"


def codes() -> set[str]:
    pending, found = [errors.AiscError], set()
    while pending:
        error = pending.pop()
        found.add(error.code)
        pending += error.__subclasses__()
    return found


def test_schema_file_is_up_to_date() -> None:
    assert openapi.TARGET.read_text(encoding="utf-8") == openapi.schema(), (
        "run: uv run python scripts/openapi.py, then: cd web && npm run types"
    )


@pytest.mark.parametrize("language", ["en", "ja"])
def test_everything_the_app_can_say_is_translated(language: str) -> None:
    messages = json.loads((LOCALES / f"{language}.json").read_text(encoding="utf-8"))
    needed = {
        *(f"object.{name}" for name in COCO_CLASSES),
        *(f"error.{code}" for code in codes()),
        *(f"answer.{code}" for code in AnswerCode if code is not AnswerCode.FOUND),
        "answer.found_one",
        "answer.found_other",
        *(f"match.{kind}" for kind in MatchType),
        *(f"reason.{reason}" for reason in EventReason),
        *(f"state.{state}" for state in ComponentState),
        *(f"component.{name}" for name in ("camera", "detector", "memory", "encoder", "voice")),
    }

    assert needed - set(messages) == set()
