import numpy as np
import pytest

from ai_studio_cam.adapters.faiss_index import FaissIndex


def vectors(*rows: tuple[float, ...]) -> np.ndarray:
    return np.array(rows, np.float32)


@pytest.fixture
def index() -> FaissIndex:
    result = FaissIndex()
    result.add([10, 20, 30], vectors((1, 0), (0, 1), (0.6, 0.8)))
    return result


def test_best_match_comes_first_with_its_score(index: FaissIndex) -> None:
    found = index.search(vectors((1, 0))[0], 2)

    assert [number for number, _ in found] == [10, 30]
    assert [score for _, score in found] == pytest.approx([1, 0.6])


def test_search_among_allowed_ids(index: FaissIndex) -> None:
    query = vectors((1, 0))[0]

    assert [number for number, _ in index.search(query, 5, allowed_ids={20, 30, 99})] == [30, 20]
    assert index.search(query, 5, allowed_ids=set()) == []


def test_removed_ids_are_not_found(index: FaissIndex) -> None:
    assert index.remove([10, 99]) == 1

    assert index.size == 2
    assert [number for number, _ in index.search(vectors((1, 0))[0], 5)] == [30, 20]


def test_rebuild_replaces_everything(index: FaissIndex) -> None:
    index.rebuild([7], vectors((0, 0, 1)))

    assert index.size == 1
    assert index.search(vectors((0, 0, 1))[0], 5) == [(7, 1.0)]

    index.rebuild([], np.empty((0, 0), np.float32))

    assert index.size == 0


def test_empty_index_finds_nothing() -> None:
    index = FaissIndex()

    assert (index.size, index.remove([1]), index.search(vectors((1, 0))[0], 5)) == (0, 0, [])


def test_vectors_of_another_length_are_refused(index: FaissIndex) -> None:
    with pytest.raises(ValueError, match="length"):
        index.add([40], vectors((1, 0, 0)))
    with pytest.raises(ValueError, match="length"):
        index.search(vectors((1, 0, 0))[0], 1)
