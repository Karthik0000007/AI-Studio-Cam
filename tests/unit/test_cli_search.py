import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import pytest

from ai_studio_cam.adapters.model_store import ModelStore
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.cli import main
from ai_studio_cam.config import Paths
from ai_studio_cam.domain.types import BBox, Detection, EventReason


def fill(data_dir: Path, fixtures: Path) -> None:
    paths = Paths.from_data_dir(data_dir)
    repo = EventRepository(paths.db, SnapshotStore(paths.snapshots))
    repo.open()
    for number, (name, detections) in enumerate(
        {
            "coffee": [Detection(41, "cup", 0.9, BBox(1, 1, 5, 5))],
            "astronaut": [],
            "chelsea": [],
        }.items()
    ):
        image = cv2.imread(str(fixtures / f"{name}.png"))
        assert image is not None
        repo.add(
            image,
            captured_at=datetime.now(UTC) - timedelta(minutes=number + 1),
            reason=EventReason.MANUAL,
            faces_masked=0,
            detector_id="test",
            detections=detections,
        )
    repo.close()


def test_search_works_without_the_models(
    tmp_path: Path,
    fixtures: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AISC_DATA_DIR", str(tmp_path))
    fill(tmp_path, fixtures)

    assert main(["search", "find", "my", "cup"]) == 0

    output = capsys.readouterr()
    answer, result = output.out.splitlines()
    assert answer.startswith("found ")
    time, match, score, path = re.split(" {2,}", result, maxsplit=3)
    assert datetime.fromisoformat(time).utcoffset() is not None
    assert (match.strip(), score.strip()) == ("detected", "-")
    assert Path(path).is_file()
    assert "aisc models fetch" in output.err


@pytest.mark.model
@pytest.mark.parametrize(
    ("text", "code", "position"),
    [("宇宙飛行士", "visual_matches", 1), ("a cat", "not_detected", 2)],
)
def test_search_by_meaning(
    tmp_path: Path,
    fixtures: Path,
    models: ModelStore,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    code: str,
    position: int,
) -> None:
    from ai_studio_cam.wiring import make_embedder

    fill(tmp_path, fixtures)
    paths = Paths.from_data_dir(tmp_path)
    repo, embedder, _ = make_embedder(paths, models)
    repo.open()
    embedder.prepare()
    while embedder.step() is not None:
        pass
    newest_first = [event.image_path for event in repo.recent(3)]
    repo.close()
    monkeypatch.setenv("AISC_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("ai_studio_cam.wiring.model_store", lambda paths: models)

    assert main(["search", text]) == 0

    answer, first, *_ = capsys.readouterr().out.splitlines()
    assert answer.startswith(f"{code} ")
    assert first.replace("\\", "/").endswith(newest_first[position])
