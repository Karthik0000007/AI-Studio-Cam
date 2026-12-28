"""Join the pictures that demo.spec.ts took to an animated picture.

python make_demo.py FOLDER TARGET
"""

import json
import sys
from pathlib import Path

import cv2

WIDTH = 900
QUALITY = 80


def main(folder: Path, target: Path) -> None:
    steps = json.loads((folder / "steps.json").read_text(encoding="utf-8"))
    animation = cv2.Animation()
    frames = []
    for step in steps:
        picture = cv2.imread(str(folder / step["file"]))
        height = round(picture.shape[0] * WIDTH / picture.shape[1])
        frames.append(cv2.resize(picture, (WIDTH, height), interpolation=cv2.INTER_AREA))
    animation.frames = frames
    animation.durations = [round(step["seconds"] * 1000) for step in steps]
    animation.loop_count = 0
    if not cv2.imwriteanimation(str(target), animation, [cv2.IMWRITE_WEBP_QUALITY, QUALITY]):
        sys.exit("OpenCV cannot write this animation")
    seconds = sum(step["seconds"] for step in steps)
    print(
        f"{target}: {len(frames)} pictures, {seconds} seconds, {target.stat().st_size // 1024} KB"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
