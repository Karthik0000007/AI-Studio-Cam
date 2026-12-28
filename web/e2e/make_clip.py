"""Make the video that the browser tests use as the camera: a cup and a cat, in turns.

python make_clip.py TARGET
"""

import sys
from pathlib import Path

import cv2

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
FPS = 5
SECONDS_EACH = 12
TURNS = 8


def main(target: str) -> None:
    size = (640, 426)
    pictures = [
        cv2.resize(cv2.imread(str(FIXTURES / name)), size) for name in ("coffee.png", "chelsea.png")
    ]
    writer = cv2.VideoWriter(target, cv2.VideoWriter.fourcc(*"mp4v"), FPS, size)
    if not writer.isOpened():
        sys.exit("OpenCV cannot write this video")
    for _ in range(TURNS):
        for picture in pictures:
            for _ in range(FPS * SECONDS_EACH):
                writer.write(picture)
    writer.release()


if __name__ == "__main__":
    main(sys.argv[1])
