"""Measure the running app from outside, and write docs/BENCHMARKS.md.

    uv run python scripts/bench.py NAME --source camera:0 --minutes 60
    uv run python scripts/bench.py NAME --detector yolox_tiny --provider cuda

It needs the models (aisc models fetch). It starts its own app over a temporary folder with
10,000 made-up memories, so your memories are neither read nor changed. Without --source, a
generated video plays as the camera. Close other programs first, and plug in the laptop.
"""

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np
import psutil
from report import machine, write_section
from websockets.sync.client import connect

from ai_studio_cam import wiring
from ai_studio_cam.adapters.sqlite_repo import to_text
from ai_studio_cam.api.app import HOST, open_socket
from ai_studio_cam.config import Paths, load_settings
from ai_studio_cam.domain.classes import COCO_CLASSES

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "docs" / "BENCHMARKS.md"
RESULTS = ROOT / "docs" / "benchmarks"

MEMORIES = 10_000
SEARCHES = 100
QUESTIONS = (
    "Where is my cup?",
    "a red bicycle in the rain",
    "What happened yesterday?",
    "ノートパソコンはどこ",
    "窓の近くの花",
)
WARM_UP_S = 10.0
RAM_EVERY_S = 5.0
CLIP_S = 60
CLIP_SIZE = (1280, 720)
CLIP_FPS = 30
PICTURE_S = 6
RUN = "import sys; from ai_studio_cam.cli import main; sys.exit(main())"


# --- Calculations ------------------------------------------------------------------------


def percentiles(values: Sequence[float]) -> dict[str, float]:
    """Return the median and the value that 95% do not exceed. Both were really measured."""
    ordered = sorted(values)
    return {
        f"p{share}": round(ordered[math.ceil(len(ordered) * share / 100) - 1], 1)
        for share in (50, 95)
    }


@dataclass(frozen=True, slots=True)
class Target:
    name: str
    limit: str
    value: str
    passed: bool | None  # None if this run cannot tell


def targets(result: dict[str, Any]) -> list[Target]:
    """Compare with the limits in the plan, which were set before anything was measured."""
    ram = result["ram_mb"]
    growth = 100 * (ram["end"] / ram["start"] - 1)

    def under(name: str, limit: float, value: float, unit: str, applies: bool = True) -> Target:
        passed = value < limit if applies else None
        digits = 1 if unit == "%" else 0
        return Target(name, f"< {limit:g} {unit}", f"{value:.{digits}f} {unit}", passed)

    on_cpu, an_hour = result["provider"] == "cpu", result["minutes"] >= 60
    return [
        under("Inference p95", 250, result["inference_ms"]["p95"], "ms", on_cpu),
        under("Capture to display p95", 500, result["display_ms"]["p95"], "ms"),
        under("Search p95", 300, result["search_ms"]["p95"], "ms"),
        under("RAM", 1536, ram["peak"], "MB"),
        under("RAM growth", 5, growth, "%", an_hour),
    ]


def display_delays(stream: BinaryIO, clock: Callable[[], float] = time.time) -> Iterator[float]:
    """Yield the milliseconds between taking a picture and having received all of it."""
    size, taken = 0, 0.0
    while line := stream.readline():
        name, _, value = line.decode("latin-1").strip().partition(": ")
        if name == "Content-Length":
            size = int(value)
        elif name == "X-Timestamp":
            taken = float(value)
        elif not name and size:
            stream.read(size)
            yield (clock() - taken) * 1000
            size = 0


# --- Preparation ---------------------------------------------------------------------------


def make_clip(path: Path) -> None:
    """Two photos in turns. Each moves a little, like a scene in front of a real camera."""
    names = ("coffee.png", "chelsea.png")
    width, height = CLIP_SIZE
    margin = 40
    photos = [
        cv2.resize(
            cv2.imread(str(ROOT / "tests" / "fixtures" / name)), (width + margin, height + margin)
        )
        for name in names
    ]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), CLIP_FPS, CLIP_SIZE)
    if not writer.isOpened():
        raise SystemExit("OpenCV cannot write this video")
    for number in range(CLIP_S * CLIP_FPS):
        photo = photos[number // (PICTURE_S * CLIP_FPS) % len(photos)]
        shift = int(margin / 2 * (1 + math.sin(number / CLIP_FPS)))
        writer.write(photo[shift : shift + height, shift : shift + width])
    writer.release()


def seed(data: Path) -> None:
    """Add memories of the last three days with random objects and vectors."""
    paths = Paths.from_data_dir(data)
    repository, embedder, _ = wiring.make_embedder(paths, wiring.model_store(paths))
    del embedder
    repository.open()
    random = np.random.default_rng(0)
    vectors = random.normal(size=(MEMORIES, 768)).astype("<f4")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    picture = cv2.imencode(".jpg", np.full((48, 64, 3), 128, np.uint8))[1].tobytes()
    now = datetime.now(UTC)
    encoder = repository._encoder_id
    with repository._transaction() as connection:
        for number in range(MEMORIES):
            event_id = f"{number:032x}"
            taken = to_text(now - timedelta(days=3) * (number + 1) / MEMORIES)
            image = f"{number // 1000:02}/{event_id}.jpg"
            path = paths.snapshots / image
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(picture)
            connection.execute(
                "INSERT INTO events VALUES (?, ?, 'object_appeared', ?, 64, 48, 0, 'bench')",
                (event_id, taken, image),
            )
            for class_id in random.choice(len(COCO_CLASSES), 3, replace=False):
                connection.execute(
                    "INSERT INTO detections VALUES (?, ?, ?, 0.9, 1, 1, 9, 9)",
                    (event_id, COCO_CLASSES[class_id], int(class_id)),
                )
            connection.execute(
                "INSERT INTO embeddings (event_id, encoder_id, status, vector)"
                " VALUES (?, ?, 'ready', ?)",
                (event_id, encoder, vectors[number].tobytes()),
            )
    repository.close()


def link_models(data: Path) -> None:
    models = Paths.from_data_dir(load_settings().data_dir).models
    if not models.is_dir():
        raise SystemExit("The models are not installed. Run: aisc models fetch")
    (data / "models").mkdir(parents=True)
    for model in models.iterdir():
        target = data / "models" / model.name
        try:
            os.link(model, target)
        except OSError:
            shutil.copyfile(model, target)  # On another drive.


# --- Measuring -------------------------------------------------------------------------------


class App:
    """The real app in its own process."""

    def __init__(self, data: Path, options: argparse.Namespace) -> None:
        with open_socket(0) as listener:
            port = listener.getsockname()[1]
        self._address = f"{HOST}:{port}"
        source = options.source or f"file:{data / 'clip.mp4'}"
        command = [sys.executable, "-c", RUN, "serve", "--no-browser", "--port", str(port)]
        environment = {
            **os.environ,
            "AISC_DATA_DIR": str(data),
            "AISC_DETECTOR": options.detector,
            "AISC_PROVIDER": options.provider,
            "AISC_MEMORY_ENABLED": "true",
        }
        self._log = (data / "app.txt").open("wb")
        self._process = subprocess.Popen(
            [*command, "--source", source], env=environment, stdout=self._log, stderr=self._log
        )

    def close(self) -> None:
        # On Windows, the Python of a virtual environment starts the real one.
        family = [*psutil.Process(self._process.pid).children(recursive=True), self._process]
        for process in family:
            process.kill()
        # Otherwise Windows would not let the temporary folder, with its pictures, be deleted.
        psutil.wait_procs(family, timeout=10)
        self._log.close()

    def request(self, method: str, path: str, body: object = None) -> Any:
        request = urllib.request.Request(
            f"http://{self._address}{path}",
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read()
        return json.loads(data) if path.startswith("/api/") else data.decode()

    def states(self) -> dict[str, tuple[str, str | None]]:
        parts = self.request("GET", "/api/v1/status")["components"]
        return {part["name"]: (part["state"], part["code"]) for part in parts}

    def wait_until_ready(self, names: set[str]) -> None:
        deadline = time.monotonic() + 120
        states: dict[str, tuple[str, str | None]] = {}
        while time.monotonic() < deadline:
            try:
                states = self.states()
            except OSError:
                time.sleep(0.2)
                continue
            if failed := [f"{n}: {s[1]}" for n, s in states.items() if s[0] == "failed"]:
                raise SystemExit(f"The app does not work. {', '.join(failed)}")
            if all(states[name][0] == "ready" for name in names):
                return
            time.sleep(0.2)
        raise SystemExit(f"The app was not ready in time: {states}")

    def dropped(self) -> int:
        found = re.search(
            r"^aisc_dropped_frames_total (\d+)", self.request("GET", "/metrics"), re.M
        )
        assert found
        return int(found[1])

    def memory_mb(self) -> tuple[float, float]:
        """Return the RAM in use and the address space that was asked for.

        The second is much larger, because libraries reserve buffers that they never touch.
        But it cannot shrink when other programs need RAM, so it also shows a slow leak.
        """
        root = psutil.Process(self._process.pid)
        infos = [each.memory_info() for each in (root, *root.children(recursive=True))]
        windows = platform.system() == "Windows"
        reserved = sum(info.private if windows else info.vms for info in infos)
        return sum(info.rss for info in infos) / 1024**2, reserved / 1024**2

    def video(self) -> Any:
        return urllib.request.urlopen(f"http://{self._address}/api/v1/stream.mjpg", timeout=30)

    def live(self) -> Any:
        return connect(f"ws://{self._address}/api/v1/live", proxy=None, compression=None)


class Measurement:
    """Collects numbers in threads until it is stopped, like a browser with the live view."""

    def __init__(self, app: App) -> None:
        self._app = app
        self._stopping = threading.Event()
        self.inference: list[float] = []
        self.display: list[float] = []
        self.ram: list[float] = []
        self.reserved: list[float] = []

    @contextmanager
    def running(self) -> Iterator[None]:
        jobs = (self._watch_video, self._watch_results, self._watch_ram)
        threads = [threading.Thread(target=job, daemon=True) for job in jobs]
        for thread in threads:
            thread.start()
        try:
            yield
        finally:
            self._stopping.set()
            for thread in threads:
                thread.join(10)

    def _watch_video(self) -> None:
        with self._app.video() as stream:
            for delay in display_delays(stream):
                self.display.append(delay)
                if self._stopping.is_set():
                    return

    def _watch_results(self) -> None:
        with self._app.live() as live:
            while not self._stopping.is_set():
                message = json.loads(live.recv(timeout=30))
                if message["type"] == "frame":
                    self.inference.append(message["inference_ms"])
                elif any(
                    part["code"] == "source_ended" for part in message["status"]["components"]
                ):
                    # Play the generated video again.
                    self._app.request("POST", "/api/v1/session/stop")
                    self._app.request("POST", "/api/v1/session/start")

    def _watch_ram(self) -> None:
        while not self._stopping.is_set():
            ram, reserved = self._app.memory_mb()
            self.ram.append(ram)
            self.reserved.append(reserved)
            self._stopping.wait(RAM_EVERY_S)


def search_times(app: App) -> list[float]:
    times = []
    for number in range(SEARCHES):
        started = time.perf_counter()
        app.request("POST", "/api/v1/search", {"text": QUESTIONS[number % len(QUESTIONS)]})
        times.append((time.perf_counter() - started) * 1000)
    return times


def measure(options: argparse.Namespace) -> dict[str, Any]:
    # It fails loudly if it cannot be deleted, because it can contain pictures of the camera.
    with tempfile.TemporaryDirectory(prefix="aisc-bench-") as folder:
        data = Path(folder)
        link_models(data)
        if options.source is None:
            make_clip(data / "clip.mp4")
        seed(data)
        app = App(data, options)
        try:
            app.wait_until_ready({"memory", "encoder"})
            app.request("POST", "/api/v1/session/start")
            app.wait_until_ready({"camera", "detector", "memory", "encoder"})
            app.request("POST", "/api/v1/search", {"text": QUESTIONS[1]})
            time.sleep(WARM_UP_S)
            measurement, dropped = Measurement(app), app.dropped()
            started = time.monotonic()
            with measurement.running():
                time.sleep(options.minutes * 60)
                seconds = time.monotonic() - started
                results, dropped = len(measurement.inference), app.dropped() - dropped
                # The camera stays on, because that is when people search.
                searches = search_times(app)
        finally:
            app.close()
    battery = psutil.sensors_battery()
    return {
        "name": options.name,
        "date": f"{datetime.now(UTC):%Y-%m-%d}",
        "machine": machine(),
        "gpu": gpu_name() if options.provider == "cuda" else None,
        "power": "battery" if battery and not battery.power_plugged else "mains",
        "versions": {
            "python": platform.python_version(),
            "onnxruntime": _runtime_version(),
            "opencv": cv2.__version__,
            "faiss": version("faiss-cpu"),
        },
        "source": "camera" if (options.source or "").startswith("camera:") else "video",
        "detector": options.detector,
        "provider": options.provider,
        "minutes": round(seconds / 60, 1),
        "memories": MEMORIES,
        "results": results,
        "fps": round(results / seconds, 1),
        "dropped_frames": dropped,
        "inference_ms": percentiles(measurement.inference),
        "display_ms": percentiles(measurement.display),
        "search_ms": percentiles(searches),
        "ram_mb": {
            "start": round(measurement.ram[0]),
            "end": round(measurement.ram[-1]),
            "peak": round(max(measurement.ram)),
        },
        "reserved_mb": {
            "start": round(measurement.reserved[0]),
            "end": round(measurement.reserved[-1]),
        },
    }


def _runtime_version() -> str:
    import onnxruntime

    return str(onnxruntime.__version__)


def gpu_name() -> str:
    command = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


# --- Report ------------------------------------------------------------------------------------


def markdown(results: Sequence[dict[str, Any]]) -> str:
    def pair(values: dict[str, float]) -> str:
        return f"{values['p50']:.0f} / {values['p95']:.0f} ms"

    lines = [
        "| Run | Detector | Runs on | Camera | Minutes | Results per second | Dropped frames"
        " | Inference p50 / p95 | Capture to display p50 / p95 | Search p50 / p95"
        " | RAM start / end / peak |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        ram = r["ram_mb"]
        lines.append(
            f"| {r['name']} | `{r['detector']}` | {r['provider']} | {r['source']}"
            f" | {r['minutes']:g} | {r['fps']} | {r['dropped_frames']}"
            f" | {pair(r['inference_ms'])} | {pair(r['display_ms'])} | {pair(r['search_ms'])}"
            f" | {ram['start']} / {ram['end']} / {ram['peak']} MB |"
        )
    lines += ["", "| Run | Target | Limit | Measured | Result |", "|---|---|---|---|---|"]
    words = {True: "pass", False: "**fail**", None: "does not apply to this run"}
    for r in results:
        for target in targets(r):
            lines.append(
                f"| {r['name']} | {target.name} | {target.limit} | {target.value}"
                f" | {words[target.passed]} |"
            )
    lines += ["", "| Run | Date | Computer | Power | Versions |", "|---|---|---|---|---|"]
    for r in results:
        computer = r["machine"] + (f", {r['gpu']}" if r["gpu"] else "")
        versions = ", ".join(f"{name} {number}" for name, number in r["versions"].items())
        lines.append(f"| {r['name']} | {r['date']} | {computer} | {r['power']} | {versions} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name", help="name of this run, such as laptop-yolox_s-cpu")
    parser.add_argument("--source", help="camera:<number>, default: a generated video")
    parser.add_argument("--minutes", type=float, default=1.0, help="default: 1")
    parser.add_argument("--detector", choices=["yolox_s", "yolox_tiny"], default="yolox_s")
    parser.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    options = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+", options.name):
        parser.error("the name may contain letters, digits, dots, hyphens and underscores")
    result = measure(options)
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    (RESULTS / f"{options.name}.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    everything = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(RESULTS.glob("*.json"))
    ]
    write_section(DOCUMENT, "results", markdown(everything))
    for target in targets(result):
        outcome = {True: "PASS", False: "FAIL", None: "n/a "}[target.passed]
        print(f"{outcome}  {target.name}: {target.value} (limit {target.limit})")


if __name__ == "__main__":
    main()
