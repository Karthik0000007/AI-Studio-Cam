from pathlib import Path

import eval_retrieval as evaluation
import numpy as np
import pytest
import report


def scores(en: float, ja: float) -> dict[str, float]:
    return {"en": en, "ja": ja}


def test_metrics_count_the_first_relevant_picture() -> None:
    similarity = np.array([[0.9, 0.1, 0.2], [0.5, 0.4, 0.3], [0.1, 0.2, 0.3]])
    relevant = [{0}, {2}, {0, 1}]

    result = evaluation.metrics(similarity, relevant)

    assert result == {
        "queries": 3,
        "recall_at_1": pytest.approx(1 / 3),
        "recall_at_5": 1.0,
        "mrr": pytest.approx((1 + 1 / 3 + 1 / 2) / 3),
    }


def test_threshold_separates_relevant_from_other_pictures() -> None:
    similarity = np.array([[0.30, 0.10, 0.12], [0.08, 0.28, 0.11]])

    threshold = evaluation.calibrate(similarity, [{0}, {1}])

    assert 0.12 < threshold <= 0.28
    assert evaluation.separation(similarity, [{0}, {1}], threshold) == (1.0, 1.0)


@pytest.mark.parametrize(
    ("siglip2", "ly_clip", "expected"),
    [
        (scores(0.8, 0.7), scores(0.6, 0.75), "siglip2"),
        (scores(0.7, 0.6), scores(0.65, 0.8), "ly_clip"),
        (scores(0.8, 0.6), scores(0.6, 0.8), "both"),
        (scores(0.8, 0.6), scores(0.7, 0.69), "siglip2"),
        (scores(0.7, 0.7), scores(0.7, 0.7), "siglip2"),
    ],
)
def test_decision_rule(siglip2: dict[str, float], ly_clip: dict[str, float], expected: str) -> None:
    assert evaluation.decide({"siglip2": siglip2, "ly_clip": ly_clip}) == expected


def test_own_queries_must_name_existing_photos(tmp_path: Path) -> None:
    (tmp_path / "desk.jpg").write_bytes(b"")
    queries = tmp_path / "queries.toml"
    queries.write_text(
        '[[query]]\nlanguage = "ja"\ntext = "赤いペン"\nphotos = ["desk.jpg", "gone.jpg"]\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match=r"gone\.jpg"):
        evaluation.load_own_set(tmp_path, queries)

    (tmp_path / "gone.jpg").write_bytes(b"")

    photos, found = evaluation.load_own_set(tmp_path, queries)
    assert [photo.name for photo in photos] == ["desk.jpg", "gone.jpg"]
    assert found == {"ja": [("赤いペン", {0, 1})]}


def test_chosen_images_do_not_depend_on_their_order() -> None:
    ids = list(range(1000))

    chosen = evaluation.choose_images(ids, 10)

    assert chosen == evaluation.choose_images(ids[::-1], 10)
    assert len(set(chosen)) == 10


def test_report_section_is_replaced_and_the_rest_kept(tmp_path: Path) -> None:
    document = tmp_path / "EVALUATION.md"
    document.write_text(
        "# Title\n\n<!-- begin a -->\nold\n<!-- end a -->\n\nText\n", encoding="utf-8"
    )

    report.write_section(document, "a", "new")

    assert document.read_text(encoding="utf-8") == (
        "# Title\n\n<!-- begin a -->\nnew\n<!-- end a -->\n\nText\n"
    )
    with pytest.raises(ValueError, match="no section"):
        report.write_section(document, "b", "new")
