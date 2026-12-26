"""Run every check that must pass before a task is done. Stops at the first failure."""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    [sys.executable, "-m", "ruff", "check", "."],
    [sys.executable, "-m", "ruff", "format", "--check", "."],
    [sys.executable, "-m", "mypy", "--strict", "src"],
    [sys.executable, "-m", "pytest"],
]


def run(steps: Sequence[Sequence[str]]) -> int:
    for step in steps:
        print(f"\n> {' '.join(step[1:])}", flush=True)
        code = subprocess.run(step, cwd=ROOT, check=False).returncode
        if code != 0:
            print(f"\nFAILED (exit {code}): {' '.join(step[1:])}", file=sys.stderr)
            return code
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(run(STEPS))
