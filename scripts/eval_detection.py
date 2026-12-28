"""Measure how well the detectors find objects, and write docs/EVALUATION.md.

    uv run python scripts/eval_detection.py --data DATA_FOLDER

The public set is the same 500 images of COCO val2017 as in eval_retrieval.py. They are
downloaded into DATA_FOLDER. Add --own evaluation-photos to include your own photos, which are
described in docs/evaluation/own_objects.toml.
"""

import argparse
import contextlib
import io
import json
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from eval_retrieval import SAMPLE_SIZE, choose_images, coco_annotations, coco_images
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from report import machine, write_section

from ai_studio_cam.adapters.yolox import INPUT_SIZES, YoloxDetector
from ai_studio_cam.config import Paths, Settings, load_settings
from ai_studio_cam.domain.types import BBox, Detection
from ai_studio_cam.wiring import model_store

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "docs" / "EVALUATION.md"
RESULTS = ROOT / "docs" / "evaluation" / "detection.json"
OWN_LABELS = ROOT / "docs" / "evaluation" / "own_objects.toml"

DESK = (
    "backpack",
    "book",
    "bottle",
    "cell phone",
    "chair",
    "cup",
    "keyboard",
    "laptop",
    "mouse",
    "remote",
    "scissors",
    "tv",
)
LIGHTS = ("bright", "dim", "backlit")
# The values with which YOLOX was evaluated by its authors, so that mAP can be compared.
OFFICIAL = {"confidence": 0.01, "nms_iou": 0.65}
SAME_PLACE = 0.5


@dataclass(frozen=True, slots=True)
class Truth:
    class_name: str
    box: BBox
    is_crowd: bool = False


@dataclass(frozen=True, slots=True)
class Counts:
    right: int = 0
    wrong: int = 0
    missed: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(
            self.right + other.right, self.wrong + other.wrong, self.missed + other.missed
        )

    @property
    def precision(self) -> float | None:
        """The share of detections that are right."""
        total = self.right + self.wrong
        return self.right / total if total else None

    @property
    def recall(self) -> float | None:
        """The share of objects that were found."""
        total = self.right + self.missed
        return self.right / total if total else None


def _area(box: BBox) -> float:
    return (box.x2 - box.x1) * (box.y2 - box.y1)


def _shared(a: BBox, b: BBox) -> float:
    width = min(a.x2, b.x2) - max(a.x1, b.x1)
    height = min(a.y2, b.y2) - max(a.y1, b.y1)
    return width * height if width > 0 and height > 0 else 0.0


def _iou(a: BBox, b: BBox) -> float:
    shared = _shared(a, b)
    return shared / (_area(a) + _area(b) - shared) if shared else 0.0


def count_boxes(detections: Sequence[Detection], truths: Sequence[Truth]) -> dict[str, Counts]:
    """Compare one image. The most confident detections choose their object first."""
    counts: dict[str, Counts] = defaultdict(Counts)
    left = [truth for truth in truths if not truth.is_crowd]
    crowds = [truth for truth in truths if truth.is_crowd]
    for found in sorted(detections, key=lambda item: -item.confidence):
        same = [truth for truth in left if truth.class_name == found.class_name]
        best = max(same, key=lambda truth: _iou(found.bbox, truth.box), default=None)
        if best is not None and _iou(found.bbox, best.box) >= SAME_PLACE:
            left.remove(best)
            counts[found.class_name] += Counts(right=1)
        elif not any(
            crowd.class_name == found.class_name
            and _shared(found.bbox, crowd.box) >= SAME_PLACE * _area(found.bbox)
            for crowd in crowds
        ):
            counts[found.class_name] += Counts(wrong=1)
        else:
            counts[found.class_name] += Counts()
    for truth in left:
        counts[truth.class_name] += Counts(missed=1)
    return counts


# --- Own photos --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Photo:
    file: str
    light: str
    objects: frozenset[str]


def load_photos(folder: Path, labels: Path) -> list[Photo]:
    photos = []
    for item in tomllib.loads(labels.read_text(encoding="utf-8")).get("photo", []):
        photo = Photo(item["file"], item["light"], frozenset(item["objects"]))
        if not (folder / photo.file).is_file():
            raise SystemExit(f"{photo.file}: there is no such photo")
        if photo.light not in LIGHTS:
            raise SystemExit(f"{photo.file}: the light must be one of {', '.join(LIGHTS)}")
        if unknown := photo.objects - set(DESK):
            raise SystemExit(f"{photo.file}: unknown objects: {', '.join(sorted(unknown))}")
        photos.append(photo)
    return photos


def count_photos(photos: Iterable[Photo], seen: Mapping[str, set[str]]) -> dict[str, Counts]:
    """Count by light whether an object was found anywhere in the photo."""
    counts: dict[str, Counts] = defaultdict(Counts)
    for photo in photos:
        found = seen[photo.file]
        counts[photo.light] += Counts(
            len(found & photo.objects), len(found - photo.objects), len(photo.objects - found)
        )
    return counts


# --- Measuring -----------------------------------------------------------------------------


def make_detector(name: str, *, confidence: float, nms_iou: float) -> YoloxDetector:
    path = model_store(Paths.from_data_dir(load_settings().data_dir)).path(name)
    detector = YoloxDetector(path, INPUT_SIZES[name], confidence, nms_iou, "cpu")
    detector.load()
    return detector


def average_precision(
    truth: dict[str, Any], ids: list[int], found: list[dict[str, Any]]
) -> dict[str, Any]:
    """Return the official COCO numbers in percent."""
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = truth
        coco.createIndex()
        evaluation = COCOeval(coco, coco.loadRes(found), "bbox")
        evaluation.params.imgIds = ids
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    names = ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")
    return {
        name: round(100 * float(value), 1)
        for name, value in zip(names, evaluation.stats, strict=False)
    }


def measure_public(name: str, data: Path) -> dict[str, Any]:
    truth = coco_annotations(data, "instances")
    files = {image["id"]: image["file_name"] for image in truth["images"]}
    ids = choose_images(files, SAMPLE_SIZE)
    categories = {item["id"]: item["name"] for item in truth["categories"]}
    numbers = {category: number for number, category in categories.items()}
    objects: dict[int, list[Truth]] = defaultdict(list)
    for item in truth["annotations"]:
        x, y, width, height = item["bbox"]
        box = BBox(x, y, x + width, y + height)
        objects[item["image_id"]].append(
            Truth(categories[item["category_id"]], box, bool(item["iscrowd"]))
        )
    defaults = Settings.model_fields
    app = {key: defaults[key].default for key in ("confidence", "nms_iou")}
    official, as_used = make_detector(name, **OFFICIAL), make_detector(name, **app)

    found: list[dict[str, Any]] = []
    counts: dict[str, Counts] = defaultdict(Counts)
    for number, path in zip(ids, coco_images(data, [files[number] for number in ids]), strict=True):
        image = cv2.imread(str(path))
        for item in official.detect(image):
            box = item.bbox
            found.append(
                {
                    "image_id": number,
                    "category_id": numbers[item.class_name],
                    "bbox": [box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1],
                    "score": item.confidence,
                }
            )
        for class_name, more in count_boxes(as_used.detect(image), objects[number]).items():
            counts[class_name] += more
    everything = sum(counts.values(), Counts())
    return {
        "images": len(ids),
        "app_settings": app,
        **average_precision(truth, ids, found),
        "all_classes": _shares(everything),
        "desk_classes": {class_name: _shares(counts[class_name]) for class_name in DESK},
    }


def measure_own(name: str, folder: Path, photos: Sequence[Photo]) -> dict[str, Any]:
    defaults = Settings.model_fields
    detector = make_detector(
        name, confidence=defaults["confidence"].default, nms_iou=defaults["nms_iou"].default
    )
    seen = {}
    for photo in photos:
        found = detector.detect(cv2.imread(str(folder / photo.file)))
        seen[photo.file] = {item.class_name for item in found} & set(DESK)
    counts = count_photos(photos, seen)
    return {
        light: {"photos": sum(photo.light == light for photo in photos), **_shares(counts[light])}
        for light in LIGHTS
    }


def _shares(counts: Counts) -> dict[str, Any]:
    def rounded(share: float | None) -> float | None:
        return None if share is None else round(share, 3)

    return {
        "objects": counts.right + counts.missed,
        "precision": rounded(counts.precision),
        "recall": rounded(counts.recall),
    }


# --- Report ------------------------------------------------------------------------------------


def markdown(results: dict[str, Any]) -> str:
    def percent(share: float | None) -> str:
        return "-" if share is None else f"{share:.0%}"

    public = results["public"]
    lines = [
        "| Detector | mAP | mAP at IoU 0.5 | Small | Medium | Large"
        " | Precision in the app | Recall in the app |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in public.items():
        used = r["all_classes"]
        lines.append(
            f"| `{name}` | {r['map']} | {r['map_50']} | {r['map_small']} | {r['map_medium']}"
            f" | {r['map_large']} | {percent(used['precision'])} | {percent(used['recall'])} |"
        )
    names = list(public)
    head = " | ".join(f"`{name}` precision / recall" for name in names)
    lines += ["", f"| Object | In the images | {head} |", "|---|---|" + "---|" * len(names)]
    for desk in DESK:
        cells = [public[name]["desk_classes"][desk] for name in names]
        shares = " | ".join(f"{percent(c['precision'])} / {percent(c['recall'])}" for c in cells)
        lines.append(f"| {desk} | {cells[0]['objects']} | {shares} |")
    if own := results.get("own"):
        lines += ["", f"| Own photos | Photos | {head} |", "|---|---|" + "---|" * len(names)]
        for light in LIGHTS:
            cells = [own[name][light] for name in names]
            shares = " | ".join(
                f"{percent(c['precision'])} / {percent(c['recall'])}" for c in cells
            )
            lines.append(f"| {light} | {cells[0]['photos']} | {shares} |")
    lines += ["", f"Measured on {results['machine']}."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True, help="folder for the public set")
    parser.add_argument("--own", type=Path, help="folder with your own photos")
    options = parser.parse_args()
    names = list(INPUT_SIZES)
    photos = load_photos(options.own, OWN_LABELS) if options.own else []
    if options.own and not photos:
        raise SystemExit(f"{OWN_LABELS} does not describe any photo yet")
    coco_annotations(options.data, "instances")  # Download it once, not once per detector.
    with ThreadPoolExecutor(len(names)) as pool:
        public = pool.map(lambda name: measure_public(name, options.data), names)
        results: dict[str, Any] = {"public": dict(zip(names, public, strict=True))}
    if photos:
        results["own"] = {name: measure_own(name, options.own, photos) for name in names}
    results["machine"] = machine()
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_section(DOCUMENT, "detection", markdown(results))


if __name__ == "__main__":
    main()
