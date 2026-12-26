"""The check script is the gate for every task, so its failures must be loud."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def check() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check", ROOT / "scripts" / "check.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_steps_run_in_the_planned_order(check: ModuleType) -> None:
    assert check.STEPS == [
        [sys.executable, "-m", "ruff", "check", "."],
        [sys.executable, "-m", "ruff", "format", "--check", "."],
        [sys.executable, "-m", "mypy", "--strict", "src"],
        [sys.executable, "-m", "pytest"],
    ]


def test_first_failure_stops_the_run_and_sets_the_exit_code(
    check: ModuleType, tmp_path: Path
) -> None:
    before, after = tmp_path / "before", tmp_path / "after"

    code = check.run(
        [
            python(f"open({str(before)!r}, 'w').close()"),
            python("raise SystemExit(3)"),
            python(f"open({str(after)!r}, 'w').close()"),
        ]
    )

    assert code == 3
    assert before.exists()
    assert not after.exists()


def test_all_steps_passing_returns_zero(check: ModuleType) -> None:
    assert check.run([python("pass"), python("pass")]) == 0


def test_steps_run_from_the_repository_root(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    code = f"import os; raise SystemExit(not os.path.samefile(os.getcwd(), {str(ROOT)!r}))"

    assert check.run([python(code)]) == 0
