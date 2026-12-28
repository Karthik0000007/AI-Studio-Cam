"""The ``aisc`` command."""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

from ai_studio_cam import __version__
from ai_studio_cam.config import Paths, load_settings, user_zone
from ai_studio_cam.domain.errors import AiscError, ModelCorrupt, ModelMissing
from ai_studio_cam.domain.types import ComponentState, ComponentStatus, FrameResult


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
    doctor.add_argument("--camera", action="store_true", help="also open the camera briefly")
    doctor.set_defaults(run=_doctor)

    serve = commands.add_parser("serve", help="start the app and open it in the browser")
    serve.add_argument("--source", help="camera:<number> or file:<path>, default: AISC_SOURCE")
    serve.add_argument("--port", type=int, help="default: AISC_PORT")
    serve.add_argument("--no-browser", action="store_true", help="only print the address")
    serve.set_defaults(run=_serve)

    run = commands.add_parser("run", help="watch a camera or video and print what is detected")
    run.add_argument("--source", help="camera:<number> or file:<path>, default: AISC_SOURCE")
    run.add_argument(
        "--memory",
        action=argparse.BooleanOptionalAction,
        help="save memories or not, default: AISC_MEMORY_ENABLED",
    )
    run.set_defaults(run=_run)

    search = commands.add_parser("search", help="search the saved memories")
    search.add_argument("text", nargs="+", help="a question in English or Japanese")
    search.add_argument("--limit", type=int, default=20, help="default: 20")
    search.set_defaults(run=_search)

    cameras = commands.add_parser("cameras", help="list the cameras that deliver an image")
    cameras.set_defaults(run=_cameras)

    models = commands.add_parser("models", help="list or download the AI models")
    actions = models.add_subparsers(dest="action", required=True, metavar="ACTION")
    listing = actions.add_parser("list", help="show which models are installed")
    listing.set_defaults(run=_models_list)
    fetch = actions.add_parser("fetch", help="download models and verify their checksums")
    fetch.add_argument("ids", nargs="*", metavar="ID", help="default: all but optional ones")
    fetch.add_argument("--voice", action="store_true", help="also fetch the speech models")
    fetch.set_defaults(run=_models_fetch)
    return parser


def _doctor(options: argparse.Namespace) -> int:
    from ai_studio_cam.doctor import diagnose, report

    text, healthy = report(diagnose(load_settings(), camera=options.camera))
    print(text)
    return 0 if healthy else 1


def _serve(options: argparse.Namespace) -> int:
    import webbrowser

    from ai_studio_cam import wiring
    from ai_studio_cam.api.app import HOST, Server, create_app, open_socket, web_folder
    from ai_studio_cam.logs import setup_logging

    settings = load_settings(**_given(source=options.source, port=options.port))
    address = f"http://{HOST}:{settings.port}"

    def announce() -> None:
        print(f"AI Studio Cam runs at {address} (stop it with Ctrl+C)", flush=True)
        if not options.no_browser:
            webbrowser.open(address)

    with open_socket(settings.port) as listener:
        setup_logging(Paths.from_data_dir(settings.data_dir).logs, sys.stderr)
        app = create_app(wiring.make_studio(settings), settings.port, web_folder())
        Server(app, listener, announce).run()
    return 0


def _given(**options: object) -> dict[str, object]:
    """Return the options that were used. The others come from the environment."""
    return {name: value for name, value in options.items() if value is not None}


def _run(options: argparse.Namespace) -> int:
    from ai_studio_cam import wiring
    from ai_studio_cam.adapters.camera import make_source
    from ai_studio_cam.logs import setup_logging
    from ai_studio_cam.runtime.pipeline import Pipeline
    from ai_studio_cam.runtime.studio import load_preferences

    settings = load_settings(**_given(source=options.source, memory_enabled=options.memory))
    paths = Paths.from_data_dir(settings.data_dir)
    setup_logging(paths.logs, sys.stderr)
    models = wiring.model_store(paths)
    source = make_source(settings.source, settings.width, settings.height)
    if settings.source.startswith("file:"):
        # A camera can come back, so it is retried. A bad file is reported at once.
        source.open()
        source.close()
    detector = wiring.make_detector(settings, models)
    memory = None
    if settings.memory_enabled:
        repository, embedder, _ = wiring.make_embedder(paths, models)
        repository.open()
        # How long memories are kept, for example, may have been changed in the app.
        chosen = load_preferences(repository, settings)
        memory = wiring.make_memory(chosen, repository, embedder, models)
        memory.set_enabled(True)

    def handle(result: FrameResult) -> None:
        _print_result(result)
        if memory is not None:
            memory.observe(result)

    if memory is not None:
        memory.start()
        if _print_failure(memory.status()):
            return 1
    pipeline = Pipeline(source, detector, handle)
    pipeline.start()
    try:
        while not pipeline.wait_finished(0.2):
            pass
        _, detector_status = pipeline.statuses()
    except KeyboardInterrupt:
        return 0
    finally:
        pipeline.stop()
        if memory is not None:
            memory.stop()
    return 1 if _print_failure(detector_status) else 0


def _search(options: argparse.Namespace) -> int:
    from ai_studio_cam import wiring
    from ai_studio_cam.runtime.studio import load_preferences
    from ai_studio_cam.search.service import SearchService

    settings = load_settings()
    paths = Paths.from_data_dir(settings.data_dir)
    repository, embedder, index = wiring.make_embedder(paths, wiring.model_store(paths))
    # Only reads, so this also works while the app is running and saving.
    repository.open()
    try:
        zone = user_zone(load_preferences(repository, settings))
        index.rebuild(*repository.ready_embeddings())
        embedder.load()
        if embedder.status().state is ComponentState.FAILED:
            print(
                f"Search by meaning is off ({embedder.status().code}). Run: aisc models fetch",
                file=sys.stderr,
            )
        service = SearchService(
            repository,
            index,
            embedder.encode_text,
            weak_below=wiring.WEAK_BELOW,
            now=lambda: datetime.now(UTC),
            time_zone=lambda: zone,
        )
        response = service.query(" ".join(options.text), options.limit)
    finally:
        repository.close()
    print(response.answer_code, json.dumps(response.answer_params, default=str))
    for result in response.results:
        time = result.event.captured_at.astimezone(zone).isoformat(timespec="seconds")
        score = "-" if result.score is None else f"{result.score:.3f}"
        match_type = f"{result.match_type}{' (weak)' if result.is_weak else ''}"
        path = paths.snapshots / result.event.image_path
        print(f"{time}  {match_type:<13}  {score:<5}  {path}")
    return 0


def _print_failure(status: ComponentStatus) -> bool:
    if status.state is not ComponentState.FAILED:
        return False
    print(f"Error ({status.code}): {status.detail}", file=sys.stderr)
    return True


def _print_result(result: FrameResult) -> None:
    line = {
        "frame_id": result.frame.frame_id,
        "captured_at": result.frame.captured_at.isoformat(),
        "inference_ms": round(result.inference_ms, 1),
        "detections": [
            {
                "class": found.class_name,
                "confidence": round(found.confidence, 3),
                "box": [
                    round(value, 1)
                    for value in (found.bbox.x1, found.bbox.y1, found.bbox.x2, found.bbox.y2)
                ],
            }
            for found in result.detections
        ],
    }
    print(json.dumps(line), flush=True)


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
        print(f"{spec.id:<18} {state:<10} {spec.license}")
    return 0


def _models_fetch(options: argparse.Namespace) -> int:
    from ai_studio_cam.adapters.model_store import ModelStore, load_manifest

    store = ModelStore(Paths.from_data_dir(load_settings().data_dir).models, load_manifest())
    ids = {store.spec(model_id).id for model_id in options.ids}
    groups = ({"voice"} if options.voice else set()) | (set() if ids else {None})
    for spec in [spec for spec in store.specs if spec.id in ids or spec.extra in groups]:
        print(f"{spec.id}: {store.fetch(spec.id)}")
    return 0
