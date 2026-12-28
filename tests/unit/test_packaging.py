"""Packaging rules that every phase of the rebuild depends on."""

import ast
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "ai_studio_cam"
FORBIDDEN = {"torch", "ultralytics", "lightning", "transformers", "pymongo"}


def load_toml(name: str) -> dict[str, Any]:
    return tomllib.loads((ROOT / name).read_text(encoding="utf-8"))


def requirement_name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement)
    assert match, f"cannot parse requirement {requirement!r}"
    return re.sub(r"[-_.]+", "-", match.group()).lower()


def runtime_requirements() -> list[str]:
    """Everything a user can install: base, extras and default groups other than dev."""
    config = load_toml("pyproject.toml")
    groups = [name for name in config["tool"]["uv"]["default-groups"] if name != "dev"]
    extras = config["project"].get("optional-dependencies", {})
    return [
        *config["project"].get("dependencies", []),
        *(item for extra in extras.values() for item in extra),
        *(item for name in groups for item in config["dependency-groups"][name]),
    ]


def locked_runtime_closure() -> set[str]:
    """Follow uv.lock from the runtime roots, so transitive packages count too."""
    packages: dict[str, list[dict[str, Any]]] = {}
    for package in load_toml("uv.lock")["package"]:
        packages.setdefault(package["name"], []).append(package)
    pending = [requirement_name(item) for item in runtime_requirements()]
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for package in packages[name]:
            extras = package.get("optional-dependencies", {}).values()
            for group in (package.get("dependencies", []), *extras):
                pending.extend(dependency["name"] for dependency in group)
    return seen


def outer_imports(source: str, package: str = "ai_studio_cam.domain") -> list[str]:
    """Return imports that are not stdlib, numpy or the domain package itself."""

    def allowed(module: str) -> bool:
        if module == "ai_studio_cam.domain" or module.startswith("ai_studio_cam.domain."):
            return True
        return module.split(".")[0] in sys.stdlib_module_names | {"numpy"}

    def modules() -> Iterator[str]:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parents = package.split(".")
                    parents = parents[: len(parents) - node.level + 1]
                    base = ".".join([*parents, *([node.module] if node.module else [])])
                if base == "ai_studio_cam":
                    yield from (f"{base}.{alias.name}" for alias in node.names)
                else:
                    yield base

    return [module for module in modules() if not allowed(module)]


def test_package_imports() -> None:
    import ai_studio_cam

    assert ai_studio_cam.__version__ == "2.0.0rc1"


def test_version_option_prints_only_the_version(capsys: pytest.CaptureFixture[str]) -> None:
    from ai_studio_cam.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == "2.0.0rc1\n"


def test_cli_without_arguments_shows_help(capsys: pytest.CaptureFixture[str]) -> None:
    from ai_studio_cam.cli import main

    assert main([]) == 0
    assert "usage: aisc" in capsys.readouterr().out


def test_aisc_command_is_registered() -> None:
    (command,) = importlib.metadata.entry_points(group="console_scripts", name="aisc")

    assert command.value == "ai_studio_cam.cli:main"


def test_supported_python_range() -> None:
    assert load_toml("pyproject.toml")["project"]["requires-python"] == ">=3.12,<3.14"


def test_runtime_deps_exclude_forbidden() -> None:
    declared = {requirement_name(item) for item in runtime_requirements()}

    assert declared & FORBIDDEN == set()
    assert locked_runtime_closure() & FORBIDDEN == set()


def test_every_dependency_has_an_upper_bound() -> None:
    config = load_toml("pyproject.toml")
    groups = config.get("dependency-groups", {}).values()
    requirements = [
        *runtime_requirements(),
        *(item for group in groups for item in group),
        *config["build-system"]["requires"],
    ]

    unbounded = [item for item in requirements if not re.search(r"<|==", item.split(";")[0])]

    assert unbounded == []


def test_cpu_and_gpu_onnxruntime_cannot_be_installed_together() -> None:
    config = load_toml("pyproject.toml")
    base = {requirement_name(item) for item in config["project"]["dependencies"]}
    gpu = {requirement_name(item) for item in config["project"]["optional-dependencies"]["gpu"]}
    cpu = {requirement_name(item) for item in config["dependency-groups"]["cpu"]}

    assert not base & {"onnxruntime", "onnxruntime-gpu"}
    assert cpu == {"onnxruntime"}
    assert gpu == {"onnxruntime-gpu"}
    assert "cpu" in config["tool"]["uv"]["default-groups"]
    assert [{"group": "cpu"}, {"extra": "gpu"}] in config["tool"]["uv"]["conflicts"]


def test_domain_has_no_outer_imports() -> None:
    files = sorted((PACKAGE / "domain").rglob("*.py"))
    assert files, "the domain package is missing, so this test would check nothing"

    violations = {}
    for path in files:
        package = ".".join(path.parent.relative_to(ROOT / "src").parts)
        if found := outer_imports(path.read_text(encoding="utf-8"), package):
            violations[path.name] = found

    assert violations == {}


@pytest.mark.parametrize(
    "source",
    [
        "import cv2",
        "import numpy, onnxruntime",
        "from ai_studio_cam.adapters import camera",
        "from ai_studio_cam import config",
        "from .. import api",
        "from ..runtime.slot import LatestSlot",
        "def load():\n    import faiss",
    ],
)
def test_domain_import_check_catches_violations(source: str) -> None:
    assert outer_imports(source)


@pytest.mark.parametrize(
    "source",
    [
        "from datetime import datetime",
        "import numpy as np\nfrom numpy.typing import NDArray",
        "from . import types",
        "from .errors import AiscError",
        "from ai_studio_cam.domain.types import Frame",
        "from ai_studio_cam import domain",
    ],
)
def test_domain_import_check_accepts_allowed_imports(source: str) -> None:
    assert outer_imports(source) == []


def test_build_contains_only_the_package(tmp_path: Path) -> None:
    """Hatchling ignores .git/info/exclude, so private files need an explicit rule."""
    project = tmp_path / "project"
    project.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, project)
    shutil.copytree(
        PACKAGE, project / "src" / "ai_studio_cam", ignore=shutil.ignore_patterns("__pycache__")
    )
    (project / "models").mkdir()
    shutil.copy(ROOT / "models" / "manifest.toml", project / "models")
    for private in ("CLAUDE.md", "docs/PLAN.md", "snapshots/a.jpg", "memory.db", "models/m.onnx"):
        path = project / private
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("private", encoding="utf-8")
    uv = os.environ.get("UV") or shutil.which("uv")
    assert uv, "uv is required to build the package"

    result = subprocess.run(
        [uv, "build", "--out-dir", str(tmp_path / "dist")],
        cwd=project,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr

    (sdist,) = (tmp_path / "dist").glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        names = {name.split("/", 1)[1] for name in archive.getnames() if "/" in name}
    (wheel,) = (tmp_path / "dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        wheel_names = archive.namelist()

    allowed = {"README.md", "LICENSE", "pyproject.toml", "PKG-INFO", ".gitignore"}
    outside_package = {name for name in names if not name.startswith("src/ai_studio_cam/")}
    assert outside_package <= {*allowed, "models/manifest.toml"}
    assert "ai_studio_cam/manifest.toml" in wheel_names
    assert "ai_studio_cam/cli.py" in wheel_names
    assert {name.split("/")[0] for name in wheel_names} == {
        "ai_studio_cam",
        "ai_studio_cam-2.0.0rc1.dist-info",
    }
