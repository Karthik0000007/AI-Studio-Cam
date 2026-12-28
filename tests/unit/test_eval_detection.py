from pathlib import Path

import eval_detection as evaluation
import pytest

from ai_studio_cam.domain.types import BBox, Detection

BOX = (10.0, 10.0, 20.0, 20.0)


def found(name: str, box: tuple[float, ...] = BOX, confidence: float = 0.9) -> Detection:
    return Detection(0, name, confidence, BBox(*box))


def truth(name: str, box: tuple[float, ...] = BOX, crowd: bool = False) -> evaluation.Truth:
    return evaluation.Truth(name, BBox(*box), crowd)


def test_a_detection_counts_once_and_only_in_the_right_place() -> None:
    detections = [found("cup"), found("cup"), found("cup", (50, 50, 60, 60)), found("book")]

    counts = evaluation.count_boxes(detections, [truth("cup"), truth("mouse")])

    assert counts["cup"] == evaluation.Counts(right=1, wrong=2, missed=0)
    assert counts["book"] == evaluation.Counts(right=0, wrong=1, missed=0)
    assert counts["mouse"] == evaluation.Counts(right=0, wrong=0, missed=1)


def test_a_detection_far_from_the_object_is_wrong_and_the_object_is_missed() -> None:
    counts = evaluation.count_boxes([found("cup", (50, 50, 60, 60))], [truth("cup")])

    assert counts["cup"] == evaluation.Counts(right=0, wrong=1, missed=1)


def test_the_more_confident_detection_gets_the_object() -> None:
    shifted = found("cup", (10, 10, 20, 17), 0.5)

    counts = evaluation.count_boxes([shifted, found("cup")], [truth("cup")])

    assert counts["cup"] == evaluation.Counts(right=1, wrong=1, missed=0)


def test_a_group_is_neither_required_nor_wrong() -> None:
    """COCO marks a pile of books as one group instead of drawing a box around each."""
    pile = truth("book", (0, 0, 100, 100), crowd=True)

    counts = evaluation.count_boxes([found("book"), found("book", (30, 30, 40, 40))], [pile])

    assert counts["book"] == evaluation.Counts(right=0, wrong=0, missed=0)


def test_own_photos_are_counted_by_object_and_light() -> None:
    photos = [
        evaluation.Photo("a.jpg", "bright", frozenset({"cup", "laptop"})),
        evaluation.Photo("b.jpg", "dim", frozenset({"cup"})),
    ]
    seen = {"a.jpg": {"cup", "book"}, "b.jpg": set[str]()}

    counts = evaluation.count_photos(photos, seen)

    assert counts["bright"] == evaluation.Counts(right=1, wrong=1, missed=1)
    assert counts["dim"] == evaluation.Counts(right=0, wrong=0, missed=1)


def test_shares_without_any_case_are_unknown() -> None:
    assert evaluation.Counts(3, 1, 0).precision == 0.75
    assert evaluation.Counts(3, 0, 1).recall == 0.75
    assert evaluation.Counts(0, 0, 0).precision is None
    assert evaluation.Counts(0, 0, 0).recall is None


@pytest.mark.parametrize(
    "entry",
    [
        'file = "missing.jpg"\nlight = "dim"\nobjects = ["cup"]',
        'file = "a.jpg"\nlight = "dark"\nobjects = ["cup"]',
        'file = "a.jpg"\nlight = "dim"\nobjects = ["coffee mug"]',
    ],
    ids=["missing photo", "unknown light", "unknown object"],
)
def test_mistakes_in_the_labels_are_reported(tmp_path: Path, entry: str) -> None:
    (tmp_path / "a.jpg").touch()
    labels = tmp_path / "labels.toml"
    labels.write_text(f"[[photo]]\n{entry}\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        evaluation.load_photos(tmp_path, labels)


def test_the_template_has_no_labels_yet(tmp_path: Path) -> None:
    assert evaluation.load_photos(tmp_path, evaluation.OWN_LABELS) == []
