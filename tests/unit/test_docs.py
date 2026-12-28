"""The documents must match the code: links, commands, settings, models and defaults."""

import json
import re
import shlex
from datetime import UTC, datetime
from pathlib import Path

import pytest
from test_packaging import locked_runtime_closure

from ai_studio_cam.adapters.model_store import load_manifest
from ai_studio_cam.cli import _parser
from ai_studio_cam.config import PREFIX, Settings
from ai_studio_cam.search.parser import Intent, parse

ROOT = Path(__file__).resolve().parents[2]
# PLAN.md is a private working file that exists only on the owner's computer.
DOCUMENTS = [
    *(ROOT / name for name in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md")),
    *(path for path in sorted((ROOT / "docs").rglob("*.md")) if path.name != "PLAN.md"),
]
READMES = ("README.md", "docs/README.ja.md")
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


def shell_blocks(name: str) -> list[str]:
    return re.findall(r"^```shell\n(.*?)^```", read(name), re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_commands_exist(path: Path) -> None:
    """The README of version 0.1 described options that did not exist."""
    scripts = json.loads(read("web/package.json"))["scripts"]
    for block in shell_blocks(path.relative_to(ROOT).as_posix()):
        for line in block.splitlines():
            words = shlex.split(line, comments=True)
            if "aisc" in words:
                _parser().parse_args(words[words.index("aisc") + 1 :])
            for word in words:
                if word.startswith("scripts/"):
                    assert (ROOT / word).is_file(), line
            if words[:2] == ["npm", "run"]:
                assert words[2] in scripts, line


def test_both_readmes_have_the_same_commands() -> None:
    english, japanese = map(shell_blocks, READMES)

    assert english and english == japanese


@pytest.mark.parametrize("name", READMES)
def test_readme_numbers_come_from_the_result_files(name: str) -> None:
    text = read(name)
    detection = json.loads(read("docs/evaluation/detection.json"))["public"]
    search = json.loads(read("docs/evaluation/retrieval.json"))["sets"]["public"]["siglip2"]
    expected = []
    for detector in ("yolox_s", "yolox_tiny"):
        speed = json.loads(read(f"docs/benchmarks/laptop-video-{detector}-cpu.json"))
        quality = detection[detector]["all_classes"]
        values = [
            f"{speed['fps']:.0f}",
            f"{speed['display_ms']['p95']:.0f} ms",
            f"{speed['search_ms']['p95']:.0f} ms",
            f"{speed['ram_mb']['peak']} MB",
            f"{quality['precision'] * 100:.0f}% / {quality['recall'] * 100:.0f}%",
        ]
        expected.append(f"| `{detector}` | {' | '.join(values)} |")
        assert speed["machine"].partition("(R) Core(TM) ")[2].partition(" ")[0] in text
    for language in ("en", "ja"):
        expected.append(f"{search['languages'][language]['recall_at_5'] * 100:.0f}%")

    assert [value for value in expected if value not in text] == []


@pytest.mark.parametrize("name", READMES)
def test_example_questions_are_understood(name: str) -> None:
    rows = re.findall(r"^\| `([^`]+)` \| `([^`]+)` \|", read(name), re.MULTILINE)
    assert len(rows) == 5
    now = datetime(2026, 12, 27, 12, tzinfo=UTC)

    for row in rows:
        english, japanese = (parse(question, now, UTC) for question in row)
        assert (english.intent, english.objects) == (japanese.intent, japanese.objects), row
        assert english.time_range == japanese.time_range, row
        assert english.intent is not Intent.FIND or english.objects or english.free_text, row


def test_third_party_list_is_complete() -> None:
    listed = set(re.findall(r"^\| `([^`]+)` \|", read("docs/THIRD_PARTY.md"), re.MULTILINE))

    assert listed == locked_runtime_closure()


def test_earlier_contributor_is_credited() -> None:
    for name in (*READMES, "LICENSE"):
        assert "Hemanth Damineni" in read(name), name
