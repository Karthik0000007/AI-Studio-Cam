"""The ``aisc`` command."""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import timedelta
from typing import TYPE_CHECKING

from ai_studio_cam import __version__
from ai_studio_cam.config import Paths, Settings, load_settings
from ai_studio_cam.domain.errors import AiscError, ModelCorrupt, ModelMissing
from ai_studio_cam.domain.types import ComponentState, ComponentStatus, FrameResult

if TYPE_CHECKING:
    from ai_studio_cam.adapters.model_store import ModelStore
    from ai_studio_cam.runtime.memory_worker import MemoryWorker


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

    run = commands.add_parser("run", help="watch a camera or video and print what is detected")
    run.add_argument("--source", help="camera:<number> or file:<path>, default: AISC_SOURCE")
    run.add_argument(
        "--memory",
        action=argparse.BooleanOptionalAction,
        help="save memories or not, default: AISC_MEMORY_ENABLED",
    )
    run.set_defaults(run=_run)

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

    text, healthy = report(diagnose(load_settings(), camera=options.camera))
    print(text)
    return 0 if healthy else 1


def _run(options: argparse.Namespace) -> int:
    from ai_studio_cam.adapters import yolox
    from ai_studio_cam.adapters.camera import make_source
    from ai_studio_cam.adapters.model_store import ModelStore, load_manifest
    from ai_studio_cam.logs import setup_logging
    from ai_studio_cam.runtime.pipeline import Pipeline

    overrides = {"source": options.source, "memory_enabled": options.memory}
    settings = load_settings(
        **{key: value for key, value in overrides.items() if value is not None}
    )
    paths = Paths.from_data_dir(settings.data_dir)
    setup_logging(paths.logs, sys.stderr)
    store = ModelStore(paths.models, load_manifest())
    source = make_source(settings.source, settings.width, settings.height)
    if settings.source.startswith("file:"):
        # A camera can come back, so it is retried. A bad file is reported at once.
        source.open()
        source.close()
    detector = yolox.YoloxDetector(
        lambda: store.path(settings.detector),
        yolox.INPUT_SIZES[settings.detector],
        settings.confidence,
        settings.nms_iou,
        settings.provider,
        detector_id=settings.detector,
    )
    memory = _memory_worker(settings, paths, store) if settings.memory_enabled else None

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


def _memory_worker(settings: Settings, paths: Paths, models: "ModelStore") -> "MemoryWorker":
    from ai_studio_cam.adapters import yunet
    from ai_studio_cam.adapters.snapshot_store import SnapshotStore
    from ai_studio_cam.adapters.sqlite_repo import EventRepository
    from ai_studio_cam.domain.events import EventSelector
    from ai_studio_cam.runtime.memory_worker import MemoryWorker, Retention

    return MemoryWorker(
        EventRepository(paths.db, SnapshotStore(paths.snapshots)),
        yunet.YunetMasker(lambda: models.path("yunet")),
        EventSelector(settings.cooldown_s),
        masking=settings.face_masking,
        retention=Retention(
            timedelta(days=settings.retention_days), settings.max_storage_mb * 1024 * 1024
        ),
    )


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
    specs = [store.spec(model_id) for model_id in options.ids] or store.specs
    for spec in specs:
        print(f"{spec.id}: {store.fetch(spec.id)}")
    return 0
