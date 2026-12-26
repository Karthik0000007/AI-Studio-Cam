"""The ``aisc`` command."""

import argparse
import sys
from collections.abc import Sequence

from ai_studio_cam import __version__
from ai_studio_cam.config import Paths, load_settings
from ai_studio_cam.domain.errors import AiscError, ModelCorrupt, ModelMissing


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    options = parser.parse_args(argv)
    if options.command is None:
        parser.print_help()
        return 0
    try:
        code: int = options.run(options)
        return code
    except AiscError as error:
        print(f"Error ({error.code}): {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aisc", description="AI Studio Cam: local-first visual memory."
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", title="commands", metavar="COMMAND")

    doctor = commands.add_parser("doctor", help="check every component and suggest fixes")
    doctor.set_defaults(run=_doctor)

    cameras = commands.add_parser("cameras", help="list the cameras that deliver an image")
    cameras.set_defaults(run=_cameras)

    models = commands.add_parser("models", help="list or download the AI models")
    actions = models.add_subparsers(dest="action", required=True, metavar="ACTION")
    listing = actions.add_parser("list", help="show which models are installed")
    listing.set_defaults(run=_models_list)
    fetch = actions.add_parser("fetch", help="download models and verify their checksums")
    fetch.add_argument("ids", nargs="*", metavar="ID", help="default: every model")
    fetch.set_defaults(run=_models_fetch)
    return parser


def _doctor(options: argparse.Namespace) -> int:
    from ai_studio_cam.doctor import diagnose, report

    text, healthy = report(diagnose(load_settings()))
    print(text)
    return 0 if healthy else 1


def _cameras(options: argparse.Namespace) -> int:
    from ai_studio_cam.adapters import camera

    found = camera.list_cameras()
    for info in found:
        print(f"{info.name:<12} {info.width}x{info.height}")
    if not found:
        print("No camera delivered an image. Is another app using it?")
    return 0 if found else 1


def _models_list(options: argparse.Namespace) -> int:
    from ai_studio_cam.adapters.model_store import ModelStore, load_manifest

    store = ModelStore(Paths.from_data_dir(load_settings().data_dir).models, load_manifest())
    for spec in store.specs:
        try:
            store.path(spec.id)
            state = "installed"
        except ModelMissing:
            state = "missing"
        except ModelCorrupt:
            state = "corrupt"
        print(f"{spec.id:<12} {state:<10} {spec.license}")
    return 0


def _models_fetch(options: argparse.Namespace) -> int:
    from ai_studio_cam.adapters.model_store import ModelStore, load_manifest

    store = ModelStore(Paths.from_data_dir(load_settings().data_dir).models, load_manifest())
    specs = [store.spec(model_id) for model_id in options.ids] or store.specs
    for spec in specs:
        print(f"{spec.id}: {store.fetch(spec.id)}")
    return 0
