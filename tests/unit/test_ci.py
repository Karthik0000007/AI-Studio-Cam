"""CI must fail when a check fails, so no workflow may hide a failure.

These tests compare exact lines without comments. A job name or comment that only
mentions a tool must not satisfy them.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def workflow_files() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


def code(path: Path) -> str:
    """Return the file without comments."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(re.sub(r"(^|\s)#.*$", "", line).rstrip() for line in lines) + "\n"


def job(name: str) -> list[str]:
    """Return the stripped lines of one job, indented by two spaces under ``jobs:``."""
    text = code(WORKFLOWS / "ci.yml")
    match = re.search(rf"^  {re.escape(name)}:\n((?:    .*\n|\n)+)", text, re.MULTILINE)
    assert match, f"ci.yml has no job named {name!r}"
    return [line.strip() for line in match.group(1).splitlines() if line.strip()]


def test_there_are_workflows_to_check() -> None:
    assert workflow_files()


@pytest.mark.parametrize("pattern", [r"continue-on-error", r"\|\|", r"--exit-code", r"set \+e"])
def test_no_workflow_hides_failures(pattern: str) -> None:
    offenders = [path.name for path in workflow_files() if re.search(pattern, code(path))]

    assert offenders == []


def test_check_job_runs_the_locked_check_on_both_systems() -> None:
    lines = job("check")

    assert "os: [ubuntu-latest, windows-latest]" in lines
    assert 'python-version: "3.12"' in lines
    assert "- run: uv sync --locked" in lines
    assert "- run: uv run --locked python scripts/check.py" in lines
    # Voice is only installed after the check, which must pass without it.
    assert "- run: uv run --locked --extra voice aisc models fetch --voice" in lines
    assert "- run: uv run --locked --extra voice pytest -m model" in lines
    assert "key: models-${{ hashFiles('models/manifest.toml') }}" in lines
    assert not [line for line in lines if line.startswith(("if:", "- if:"))]


def test_web_job_checks_the_types_and_runs_every_test() -> None:
    lines = job("web")
    commands = [
        "- run: npm ci",
        "- run: npm run check-types",
        "- run: npm run build",
        "- run: npm test",
        "- run: uv sync --locked",
        # Both jobs share one cache, so both need every model.
        "- run: uv run --locked aisc models fetch --voice",
        "- run: npx playwright install --with-deps chromium",
        "- run: npm run e2e",
    ]

    assert [line for line in lines if line.startswith("- run:")] == commands
    assert "working-directory: web" in lines
    assert not [line for line in lines if line.startswith(("if:", "- if:"))]


def test_audit_covers_all_dependencies_on_both_systems() -> None:
    """pip-audit silently skips packages whose marker excludes the system it runs on."""
    lines = job("pip-audit")
    audits = [line for line in lines if line.startswith("uvx pip-audit@")]

    assert "os: [ubuntu-latest, windows-latest]" in lines
    assert lines.count("shell: bash") == 2
    assert [line.split("/")[-1] for line in audits] == ['default.txt"', 'extras.txt"']
    assert all("--strict" in line for line in audits)
    assert not [line for line in lines if line.startswith(("if:", "- if:"))]


def test_secret_scan_covers_the_pull_request_without_printing_secrets() -> None:
    lines = job("gitleaks")

    assert "if: github.event_name == 'pull_request'" in lines
    assert "BASE_SHA: ${{ github.event.pull_request.base.sha }}" in lines
    assert "HEAD_SHA: ${{ github.event.pull_request.head.sha }}" in lines
    assert "fetch-depth: 0" in lines
    # -m includes changes made while resolving a merge conflict.
    assert (
        '"$RUNNER_TEMP/gitleaks" git --no-banner --redact '
        '--log-opts="-m ${BASE_SHA}..${HEAD_SHA}" .'
    ) in lines


def test_actions_are_pinned_to_a_commit() -> None:
    uses = [
        reference
        for path in workflow_files()
        for reference in re.findall(r"uses:\s*(\S+)", code(path))
    ]

    assert uses
    assert [item for item in uses if not re.search(r"@[0-9a-f]{40}$", item)] == []


@pytest.mark.parametrize(
    "pattern",
    ["*.[jJ][pP][gG]", "*.[hH][eE][iI][cC]", "*.mp4", "*.wav", "*.m4a", "*.db", "*.onnx", ".env"],
)
def test_private_files_and_models_are_ignored(pattern: str) -> None:
    assert pattern in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
