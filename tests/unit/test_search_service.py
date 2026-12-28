from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from fakes import FakeEncoder, detection, frame_result

from ai_studio_cam.adapters.faiss_index import FaissIndex
from ai_studio_cam.adapters.snapshot_store import SnapshotStore
from ai_studio_cam.adapters.sqlite_repo import EventRepository
from ai_studio_cam.domain.types import EventReason, FrameResult, Sighting
from ai_studio_cam.search.parser import Intent
from ai_studio_cam.search.service import AnswerCode, MatchType, SearchService

TOKYO = ZoneInfo("Asia/Tokyo")
NOW = datetime(2027, 1, 15, 9, tzinfo=TOKYO)


class Memories:
    """Saved events with vectors, and the service that searches them."""

    def __init__(self, folder: Path) -> None:
        self.repo = EventRepository(
            folder / "memory.db", SnapshotStore(folder / "snapshots"), encoder_id="fake"
        )
        self.repo.open()
        self.index = FaissIndex()
        self.encoder = FakeEncoder()
        self.has_encoder = True
        self.view: FrameResult | None = None
        self.service = SearchService(
            self.repo,
            self.index,
            lambda text: self.encoder.encode_text(text) if self.has_encoder else None,
            weak_below=0.5,
            now=lambda: NOW,
            time_zone=lambda: TOKYO,
            current_view=lambda: self.view,
        )

    def save(
        self,
        *classes: str,
        ago: timedelta = timedelta(minutes=1),
        brightness: int = 0,
        embedded: bool = True,
    ) -> str:
        event = self.repo.add(
            np.full((48, 64, 3), brightness, np.uint8),
            captured_at=(NOW - ago).astimezone(UTC),
            reason=EventReason.MANUAL,
            faces_masked=0,
            detector_id="fake",
            detections=[detection(name) for name in classes],
        )
        pending = self.repo.next_pending_embedding()
        assert pending is not None
        if embedded:
            vector = self.encoder.encode_image(np.full((1, 1, 3), brightness, np.uint8))
            self.repo.save_embedding(pending.id, vector)
            self.index.add([pending.id], vector[None])
        return event.id

    def see(self, name: str, first: timedelta, last: timedelta, event: str | None = None) -> None:
        start, end = ((NOW - ago).astimezone(UTC) for ago in (first, last))
        self.repo.save_sightings([Sighting(name, start, end, event)])


@pytest.fixture
def memories(tmp_path: Path) -> Iterator[Memories]:
    result = Memories(tmp_path)
    yield result
    result.repo.close()


HOUR = timedelta(hours=1)
DAY = timedelta(days=1)


def test_last_seen_uses_sightings_and_shows_the_newest_memory_first(memories: Memories) -> None:
    old = memories.save("cell phone", ago=3 * HOUR)
    new = memories.save("cell phone", ago=2 * HOUR)
    memories.save("cup", ago=HOUR)
    memories.see("cell phone", 2 * HOUR, timedelta(minutes=4), new)

    response = memories.service.query("Where is my phone?")

    assert response.intent is Intent.LAST_SEEN
    assert response.answer_code is AnswerCode.LAST_SEEN
    assert response.answer_params == {
        "object": "cell phone",
        "at": (NOW - timedelta(minutes=4)).astimezone(UTC),
    }
    assert [result.event.id for result in response.results] == [new, old]
    assert {result.match_type for result in response.results} == {MatchType.DETECTED}


def test_last_seen_within_a_time_range(memories: Memories) -> None:
    memories.see("cup", 30 * HOUR, 20 * HOUR)
    memories.see("cup", HOUR, HOUR)

    response = memories.service.query("昨日カップを最後に見たのはいつ？")

    assert response.answer_code is AnswerCode.LAST_SEEN
    assert response.answer_params["at"] == (NOW - 20 * HOUR).astimezone(UTC)


def test_last_seen_does_not_report_a_time_outside_the_range(memories: Memories) -> None:
    memories.see("cup", 12 * HOUR, HOUR)

    at = memories.service.query("昨日カップを最後に見たのはいつ？").answer_params["at"]

    assert at == datetime(2027, 1, 15, tzinfo=TOKYO).astimezone(UTC)


def test_never_seen_object_falls_back_to_similar_pictures(memories: Memories) -> None:
    event = memories.save("cup")

    response = memories.service.query("Where is my phone?")

    assert response.answer_code is AnswerCode.NOT_SEEN
    assert response.answer_params == {"object": "cell phone"}
    assert [(r.event.id, r.match_type) for r in response.results] == [(event, MatchType.VISUAL)]


def test_find_returns_memories_with_every_object(memories: Memories) -> None:
    memories.save("laptop")
    memories.save("bottle")
    both = memories.save("bottle", "laptop", "cup")

    response = memories.service.query("Find my laptop next to a bottle")

    assert response.intent is Intent.FIND
    assert response.answer_code is AnswerCode.FOUND
    assert response.answer_params == {"count": 1, "objects": ["laptop", "bottle"]}
    assert [(r.event.id, r.match_type) for r in response.results] == [(both, MatchType.DETECTED)]


def test_find_ranks_by_similarity_and_keeps_memories_without_a_vector(memories: Memories) -> None:
    dark = memories.save("cup", brightness=0, ago=timedelta(minutes=1))
    waiting = memories.save("cup", brightness=255, ago=timedelta(minutes=2), embedded=False)
    bright = memories.save("cup", brightness=255, ago=timedelta(minutes=3))

    results = memories.service.query("bright cup").results

    assert [result.event.id for result in results] == [bright, dark, waiting]
    assert [result.score for result in results] == [pytest.approx(1), pytest.approx(0), None]
    assert not any(result.is_weak for result in results)


def test_unknown_object_is_a_visual_match_and_low_scores_are_weak(memories: Memories) -> None:
    dark = memories.save("cup", brightness=0)
    bright = memories.save("cup", brightness=255)

    response = memories.service.query("bright stapler")

    assert response.answer_code is AnswerCode.VISUAL_MATCHES
    assert response.answer_params == {"count": 2}
    assert [(r.event.id, r.match_type, r.is_weak) for r in response.results] == [
        (bright, MatchType.VISUAL, False),
        (dark, MatchType.VISUAL, True),
    ]


def test_undetected_object_is_searched_by_its_look(memories: Memories) -> None:
    event = memories.save("book")

    response = memories.service.query("find a cup")

    assert response.answer_code is AnswerCode.NOT_DETECTED
    assert response.answer_params == {"count": 1, "objects": ["cup"]}
    assert [(r.event.id, r.match_type) for r in response.results] == [(event, MatchType.VISUAL)]


def test_time_filter_applies_to_visual_matches(memories: Memories) -> None:
    memories.save("cup", ago=HOUR)
    yesterday = memories.save("cup", ago=DAY)

    response = memories.service.query("昨日の机")

    assert [result.event.id for result in response.results] == [yesterday]


def test_only_a_time_lists_what_was_saved_then(memories: Memories) -> None:
    memories.save("cup", ago=HOUR)
    older = memories.save("cup", ago=DAY + HOUR)
    newer = memories.save("cup", ago=DAY)

    response = memories.service.query("yesterday")

    assert response.answer_code is AnswerCode.FOUND
    assert [(r.event.id, r.match_type) for r in response.results] == [
        (newer, MatchType.TIME),
        (older, MatchType.TIME),
    ]


def test_recap_counts_the_memories_of_each_object(memories: Memories) -> None:
    for minutes in (28, 30):
        memories.save("cup", "cup", "book", ago=timedelta(minutes=minutes))
    memories.save("cup", ago=timedelta(minutes=31))
    memories.save("laptop", ago=HOUR)

    response = memories.service.query("What did you see 30 minutes ago?", limit=1)

    assert response.intent is Intent.RECAP
    assert response.answer_code is AnswerCode.RECAP
    assert response.answer_params == {
        "count": 3,
        "object_counts": {"cup": 3, "book": 2},
        "start": (NOW - timedelta(minutes=35)).astimezone(UTC),
        "end": (NOW - timedelta(minutes=25)).astimezone(UTC),
    }
    assert [result.match_type for result in response.results] == [MatchType.TIME]


def test_current_view_describes_the_live_picture(memories: Memories) -> None:
    memories.view = frame_result(("cup", "book", "cup"))

    response = memories.service.query("今、何が見えますか。")

    assert response.intent is Intent.CURRENT_VIEW
    assert response.answer_code is AnswerCode.IN_VIEW
    assert response.answer_params == {"object_counts": {"cup": 2, "book": 1}}
    assert response.results == ()


def test_current_view_without_objects_or_without_a_camera(memories: Memories) -> None:
    assert memories.service.query("What do you see?").answer_code is AnswerCode.VIEW_UNAVAILABLE

    memories.view = frame_result(())

    assert memories.service.query("What do you see?").answer_code is AnswerCode.VIEW_EMPTY


@pytest.mark.parametrize(
    "text", ["red stapler", "昨日の机", "yesterday", "What happened?", "", "cup"]
)
def test_nothing_saved(memories: Memories, text: str) -> None:
    response = memories.service.query(text)

    assert response.answer_code is AnswerCode.NO_MATCHES
    assert response.results == ()


def test_without_the_encoder_objects_and_times_still_work(memories: Memories) -> None:
    memories.has_encoder = False
    event = memories.save("cup", ago=DAY)

    def found(text: str) -> list[tuple[str, MatchType]]:
        return [(r.event.id, r.match_type) for r in memories.service.query(text).results]

    assert found("find a cup") == [(event, MatchType.DETECTED)]
    assert found("yesterday") == [(event, MatchType.TIME)]
    assert found("昨日の机") == [(event, MatchType.TIME)]
    assert memories.service.query("昨日の机").answer_code is AnswerCode.VISUAL_UNAVAILABLE

    response = memories.service.query("red stapler")

    assert (response.answer_code, response.results) == (AnswerCode.VISUAL_UNAVAILABLE, ())


def test_empty_question_shows_the_newest_memories(memories: Memories) -> None:
    ids = [memories.save("cup", ago=timedelta(minutes=minutes)) for minutes in (1, 2, 3)]

    response = memories.service.query("  ", limit=2)

    assert [result.event.id for result in response.results] == ids[:2]
    assert response.answer_params["count"] == 3


def test_deleted_memory_is_not_found_even_if_its_vector_is_left(memories: Memories) -> None:
    event = memories.save("cup")
    memories.repo.delete_event(event)

    assert memories.index.size == 1
    assert memories.service.query("red stapler").results == ()
