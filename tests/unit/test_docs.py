"""The documents must match the code: links, commands, settings, models and defaults."""

import re
from pathlib import Path

import pytest

from ai_studio_cam.adapters.model_store import load_manifest
from ai_studio_cam.config import PREFIX, Settings

ROOT = Path(__file__).resolve().parents[2]
# PLAN.md is a private working file that exists only on the owner's computer.
DOCUMENTS = [
    *(ROOT / name for name in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md")),
    *(path for path in sorted((ROOT / "docs").rglob("*.md")) if path.name != "PLAN.md"),
]
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def anchors(text: str) -> set[str]:
    """The names that GitHub gives to the headings."""
    headings = re.findall(r"^#+ (.+)$", FENCE.sub("", text), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-") for title in headings}


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_links_lead_somewhere(path: Path) -> None:
    broken = []
    text = FENCE.sub("", path.read_text(encoding="utf-8"))
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"https?:|mailto:", link):
            continue
        file, _, anchor = link.partition("#")
        target = (path.parent / file).resolve() if file else path
        if not target.exists() or (
            anchor and anchor not in anchors(target.read_text(encoding="utf-8"))
        ):
            broken.append(link)

    assert broken == []


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_settings_exist(path: Path) -> None:
    named = set(re.findall(rf"\b{PREFIX}[A-Z_]+[A-Z]\b", path.read_text(encoding="utf-8")))

    assert named <= {f"{PREFIX}{name}".upper() for name in Settings.model_fields}


def test_system_card_lists_every_model_with_its_licence() -> None:
    rows = [line for line in read("docs/AI_SYSTEM_CARD.md").splitlines() if line.startswith("|")]

    for spec in load_manifest().values():
        assert any(f"`{spec.id}`" in row and spec.license in row for row in rows), spec.id


def test_privacy_note_states_the_real_defaults() -> None:
    settings = Settings.model_construct()
    text = " ".join(read("docs/PRIVACY_DESIGN.md").split())

    assert not settings.memory_enabled and "Saving is off until you turn it on" in text
    assert settings.face_masking and "Masking is on by default" in text
    assert f"{settings.retention_days} days" in text
    assert f"{settings.max_storage_mb // 1024} GB" in text


def test_guideline_table_has_all_ten_principles() -> None:
    section = read("docs/AI_SYSTEM_CARD.md").partition("## AI Guidelines for Business")[2]

    assert re.findall(r"^\| (\d+)\. ", section, re.MULTILINE) == [str(n) for n in range(1, 11)]
