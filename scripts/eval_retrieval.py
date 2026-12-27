"""Measure how well text finds pictures, in English and Japanese.

    uv run python scripts/eval_retrieval.py --data FOLDER
    uv run python scripts/eval_retrieval.py --data FOLDER --own PHOTOS --ly-clip ONNX_FOLDER

The public set is 500 COCO val2017 images with COCO captions (English) and STAIR Captions
(Japanese). It is downloaded to FOLDER on the first run and must never be committed.
The own set is a folder of photos, described by docs/evaluation/own_queries.toml.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
import tomllib
import urllib.request
import zipfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from report import machine, peak_memory_mb, write_section

from ai_studio_cam.adapters.ly_clip import LyClipEncoder
from ai_studio_cam.adapters.model_store import ModelStore, load_manifest
from ai_studio_cam.adapters.onnx_clip import OnnxClipEncoder
from ai_studio_cam.adapters.siglip2 import Siglip2Encoder
from ai_studio_cam.config import Paths, load_settings

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "evaluation" / "retrieval.json"
OWN_QUERIES = ROOT / "docs" / "evaluation" / "own_queries.toml"
DOCUMENT = ROOT / "docs" / "EVALUATION.md"

COCO = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
)
STAIR = (
    "https://github.com/STAIR-Lab-CIT/STAIR-captions/raw/master/stair_captions_v1.2.tar.gz",
    "8d47b7971d2883bffcba92e2ab44918e70e22c434d80dfffc01670c1654a7735",
)
IMAGE_URL = "http://images.cocodataset.org/val2017/{}"
SAMPLE_SIZE = 500

type Queries = dict[str, list[tuple[str, set[int]]]]
type Scores = NDArray[np.floating[Any]]


# --- Metrics ---------------------------------------------------------------------------


def metrics(similarity: Scores, relevant: Sequence[set[int]]) -> dict[str, float]:
    """Rows are queries and columns are pictures. Only the first relevant one counts."""
    order = np.argsort(-similarity, axis=1, kind="stable")
    ranks = np.array(
        [
            1 + next(rank for rank, picture in enumerate(row) if picture in wanted)
            for row, wanted in zip(order.tolist(), relevant, strict=True)
        ]
    )
    return {
        "queries": len(ranks),
        "recall_at_1": float((ranks <= 1).mean()),
        "recall_at_5": float((ranks <= 5).mean()),
        "mrr": float((1 / ranks).mean()),
    }


def _split(similarity: Scores, relevant: Sequence[set[int]]) -> tuple[Scores, Scores]:
    mask = np.zeros(similarity.shape, bool)
    for row, wanted in enumerate(relevant):
        mask[row, list(wanted)] = True
    return similarity[mask], similarity[~mask]


def separation(
    similarity: Scores, relevant: Sequence[set[int]], threshold: float
) -> tuple[float, float]:
    """Return the share of relevant pictures above it and of the others below it."""
    good, bad = _split(similarity, relevant)
    return float((good >= threshold).mean()), float((bad < threshold).mean())


def calibrate(similarity: Scores, relevant: Sequence[set[int]]) -> float:
    """Return the score that best separates relevant pictures from the others."""
    good, _ = _split(similarity, relevant)
    return float(
        max(np.unique(good), key=lambda value: sum(separation(similarity, relevant, value)))
    )


def decide(recall_at_5: dict[str, dict[str, float]]) -> str:
    """The rule that was written down before measuring. It applies to the own set only."""
    siglip2, ly_clip = recall_at_5["siglip2"], recall_at_5["ly_clip"]
    leads = [round(siglip2[language] - ly_clip[language], 6) for language in ("en", "ja")]
    if min(leads) <= -0.10 and max(leads) >= 0.10:
        return "both"
    return "ly_clip" if sum(leads) < 0 else "siglip2"


# --- Data ------------------------------------------------------------------------------


def download(url: str, path: Path, sha256: str | None = None) -> Path:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as file:
            while block := response.read(1 << 20):
                file.write(block)
        partial.replace(path)
        if sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            path.unlink()
            raise SystemExit(f"{url} does not have the expected checksum")
    return path


def choose_images(ids: Iterable[int], count: int) -> list[int]:
    """Always the same ones, and not simply the lowest numbers."""
    return sorted(ids, key=lambda number: hashlib.sha256(str(number).encode()).digest())[:count]


def coco_annotations(folder: Path, name: str) -> dict[str, Any]:
    archive = download(COCO[0], folder / "coco.zip", COCO[1])
    with zipfile.ZipFile(archive) as content:
        return dict(json.loads(content.read(f"annotations/{name}_val2017.json")))


def coco_images(folder: Path, names: Sequence[str]) -> list[Path]:
    with ThreadPoolExecutor(16) as pool:
        return list(
            pool.map(lambda name: download(IMAGE_URL.format(name), folder / "images" / name), names)
        )


def load_public_set(folder: Path) -> tuple[list[Path], Queries]:
    english = coco_annotations(folder, "captions")
    names = {image["id"]: image["file_name"] for image in english["images"]}
    chosen = choose_images(names, SAMPLE_SIZE)
    captions: dict[str, dict[int, tuple[int, str]]] = {"en": {}, "ja": {}}

    def keep_first(language: str, annotations: Iterable[dict[str, Any]]) -> None:
        for item in annotations:
            entry = (item["id"], item["caption"].strip())
            old = captions[language].get(item["image_id"], entry)
            captions[language][item["image_id"]] = min(old, entry)

    keep_first("en", english["annotations"])
    archive = download(STAIR[0], folder / "stair.tar.gz", STAIR[1])
    with tarfile.open(archive) as content:
        for part in ("train", "val"):
            file = content.extractfile(f"stair_captions_v1.2_{part}.json")
            assert file is not None
            keep_first("ja", json.load(file)["annotations"])
    queries: Queries = {
        language: [(texts[number][1], {place}) for place, number in enumerate(chosen)]
        for language, texts in captions.items()
    }
    return coco_images(folder, [names[number] for number in chosen]), queries


def load_own_set(folder: Path, queries_file: Path) -> tuple[list[Path], Queries]:
    photos = sorted(
        path for path in folder.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    places = {photo.name: place for place, photo in enumerate(photos)}
    queries: Queries = {}
    for item in tomllib.loads(queries_file.read_text(encoding="utf-8")).get("query", []):
        missing = [name for name in item["photos"] if name not in places]
        if missing or not item["photos"]:
            raise SystemExit(f"{item['text']}: no such photo: {', '.join(missing) or '(none)'}")
        queries.setdefault(item["language"], []).append(
            (item["text"], {places[name] for name in item["photos"]})
        )
    return photos, queries


# --- Measuring -------------------------------------------------------------------------


def make_encoder(name: str, ly_clip: Path | None) -> OnnxClipEncoder:
    if name == "ly_clip":
        assert ly_clip is not None
        parts = ("vision.onnx", "text.onnx", "tokenizer.model")
        return LyClipEncoder(*(ly_clip / f"ly_clip_{part}" for part in parts))
    store = ModelStore(Paths.from_data_dir(load_settings().data_dir).models, load_manifest())
    return Siglip2Encoder(
        *(store.path(f"siglip2_{part}") for part in ("vision", "text", "tokenizer"))
    )


def measure(encoder: OnnxClipEncoder, photos: list[Path], queries: Queries) -> dict[str, Any]:
    encoder.load()
    image_ms, text_ms, vectors = [], [], []
    for photo in photos:
        image = cv2.imdecode(np.frombuffer(photo.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        assert image is not None, photo.name
        started = time.perf_counter()
        vectors.append(encoder.encode_image(np.asarray(image, np.uint8)))
        image_ms.append((time.perf_counter() - started) * 1000)
    pictures = np.stack(vectors)
    result: dict[str, Any] = {"encoder": encoder.id, "pictures": len(photos), "languages": {}}
    halves: dict[int, list[tuple[Scores, set[int]]]] = {0: [], 1: []}
    for language, items in queries.items():
        rows = []
        for text, _ in items:
            started = time.perf_counter()
            rows.append(pictures @ encoder.encode_text(text))
            text_ms.append((time.perf_counter() - started) * 1000)
        relevant = [wanted for _, wanted in items]
        result["languages"][language] = metrics(np.stack(rows), relevant)
        for number, pair in enumerate(zip(rows, relevant, strict=True)):
            halves[number % 2].append(pair)
    first, second = (
        (np.stack([row for row, _ in half]), [wanted for _, wanted in half])
        for half in halves.values()
    )
    threshold = calibrate(*first)
    above, below = separation(*second, threshold)
    result["weak_below"] = {
        "threshold": threshold,
        "relevant_above": above,
        "others_below": below,
    }
    for name, values in (("image_ms", image_ms), ("text_ms", text_ms)):
        result[name] = {f"p{share}": float(np.percentile(values, share)) for share in (50, 95)}
    result["peak_ram_mb"] = peak_memory_mb()
    return result


def markdown(results: dict[str, Any]) -> str:
    lines = []
    for name, title in (("public", "Public set"), ("own", "Own set")):
        measured = results["sets"].get(name)
        if not measured:
            continue
        lines += [
            f"### {title}",
            "",
            "| Encoder | Language | Queries | Recall@1 | Recall@5 | MRR |",
            "|---|---|---|---|---|---|",
        ]
        for encoder in measured.values():
            for language, values in encoder["languages"].items():
                numbers = " | ".join(
                    f"{values[key]:.3f}" for key in ("recall_at_1", "recall_at_5", "mrr")
                )
                lines.append(
                    f"| `{encoder['encoder']}` | {language} | {values['queries']} | {numbers} |"
                )
        lines += [
            "",
            "| Encoder | Image p50 / p95 | Text p50 / p95 | Peak RAM of the measuring process |"
            " `weak` below | Relevant above | Others below |",
            "|---|---|---|---|---|---|---|",
        ]
        for encoder in measured.values():
            image, text, weak = (encoder[key] for key in ("image_ms", "text_ms", "weak_below"))
            lines.append(
                f"| `{encoder['encoder']}` | {image['p50']:.0f} / {image['p95']:.0f} ms"
                f" | {text['p50']:.0f} / {text['p95']:.0f} ms | {encoder['peak_ram_mb']:.0f} MB"
                f" | {weak['threshold']:.3f} | {weak['relevant_above']:.0%}"
                f" | {weak['others_below']:.0%} |"
            )
        lines.append("")
    lines.append(f"Measured on {results['machine']}.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True, help="folder for the public set")
    parser.add_argument("--own", type=Path, help="folder with your own photos")
    parser.add_argument("--ly-clip", type=Path, help="output folder of export_ly_clip.py")
    parser.add_argument("--measure", nargs=2, metavar=("SET", "ENCODER"), help=argparse.SUPPRESS)
    options = parser.parse_args()

    if options.measure:
        chosen, encoder = options.measure
        photos, queries = (
            load_public_set(options.data)
            if chosen == "public"
            else load_own_set(options.own, OWN_QUERIES)
        )
        print(json.dumps(measure(make_encoder(encoder, options.ly_clip), photos, queries)))
        return

    results: dict[str, Any] = {"machine": machine(), "sets": {}}
    for chosen in ["public"] + (["own"] if options.own else []):
        measured = results["sets"][chosen] = {}
        for encoder in ["siglip2"] + (["ly_clip"] if options.ly_clip else []):
            print(f"{chosen}: {encoder}", file=sys.stderr, flush=True)
            # One process each, so that the peak memory belongs to one encoder.
            output = subprocess.run(
                [sys.executable, *sys.argv, "--measure", chosen, encoder],
                check=True,
                stdout=subprocess.PIPE,
            ).stdout
            measured[encoder] = json.loads(output)
    own = results["sets"].get("own", {})
    if len(own) == 2:
        recall = {
            name: {
                language: values["recall_at_5"] for language, values in item["languages"].items()
            }
            for name, item in own.items()
        }
        results["decision"] = decide(recall)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_section(DOCUMENT, "retrieval", markdown(results))
    print(markdown(results))


if __name__ == "__main__":
    main()
