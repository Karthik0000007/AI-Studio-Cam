"""Answers a question with an answer code and the memories that support it."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from enum import StrEnum
from typing import Any, Protocol

from ai_studio_cam.domain.ports import Vector, VectorIndex
from ai_studio_cam.domain.types import Candidate, FrameResult, MemoryEvent, Sighting
from ai_studio_cam.search.parser import Intent, ParsedQuery, TimeRange, parse


class MatchType(StrEnum):
    DETECTED = "detected"
    VISUAL = "visual"
    TIME = "time"


class AnswerCode(StrEnum):
    """The interface turns these into sentences, with the parameters of the answer."""

    IN_VIEW = "in_view"
    VIEW_EMPTY = "view_empty"
    VIEW_UNAVAILABLE = "view_unavailable"
    LAST_SEEN = "last_seen"
    NOT_SEEN = "not_seen"
    FOUND = "found"
    NOT_DETECTED = "not_detected"
    VISUAL_MATCHES = "visual_matches"
    VISUAL_UNAVAILABLE = "visual_unavailable"
    RECAP = "recap"
    NO_MATCHES = "no_matches"


@dataclass(frozen=True, slots=True)
class SearchResult:
    event: MemoryEvent
    match_type: MatchType
    score: float | None
    """Similarity to the question, or None if it was not compared."""
    is_weak: bool = False
    """A visual match that is probably not what was asked for."""


@dataclass(frozen=True, slots=True)
class SearchResponse:
    intent: Intent
    answer_code: AnswerCode
    answer_params: dict[str, Any] = field(default_factory=dict)
    results: tuple[SearchResult, ...] = ()


class SearchRepository(Protocol):
    def candidates(
        self,
        objects: Sequence[str] = (),
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[Candidate]: ...
    def get_many(self, event_ids: Sequence[str]) -> list[MemoryEvent]: ...
    def object_counts(
        self, start: datetime | None = None, end: datetime | None = None
    ) -> dict[str, int]: ...
    def last_sighting(
        self, class_name: str, start: datetime | None = None, end: datetime | None = None
    ) -> Sighting | None: ...


class SearchService:
    def __init__(
        self,
        repository: SearchRepository,
        index: VectorIndex,
        encode_text: Callable[[str], Vector | None],
        *,
        weak_below: float,
        now: Callable[[], datetime],
        time_zone: Callable[[], tzinfo],
        current_view: Callable[[], FrameResult | None] = lambda: None,
    ) -> None:
        """``encode_text`` returns None while the encoder is not available."""
        self._repository = repository
        self._index = index
        self._encode_text = encode_text
        self._weak_below = weak_below
        self._now = now
        self._time_zone = time_zone
        self._current_view = current_view

    def query(self, text: str, limit: int = 20) -> SearchResponse:
        query = parse(text, self._now(), self._time_zone())
        match query.intent:
            case Intent.CURRENT_VIEW:
                return self._describe_view()
            case Intent.RECAP:
                return self._recap(query, limit)
            case Intent.LAST_SEEN if query.objects:
                return self._last_seen(query, limit)
            case _:
                return self._find(query, limit)

    def _describe_view(self) -> SearchResponse:
        view = self._current_view()
        if view is None:
            return SearchResponse(Intent.CURRENT_VIEW, AnswerCode.VIEW_UNAVAILABLE)
        if not view.detections:
            return SearchResponse(Intent.CURRENT_VIEW, AnswerCode.VIEW_EMPTY)
        objects = dict(Counter(found.class_name for found in view.detections).most_common())
        return SearchResponse(Intent.CURRENT_VIEW, AnswerCode.IN_VIEW, {"object_counts": objects})

    def _recap(self, query: ParsedQuery, limit: int) -> SearchResponse:
        start, end = _bounds(query.time_range)
        candidates = self._repository.candidates(query.objects, start, end)
        if not candidates:
            return SearchResponse(query.intent, AnswerCode.NO_MATCHES)
        params = {
            "count": len(candidates),
            "object_counts": self._repository.object_counts(start, end),
            "start": start,
            "end": end,
        }
        match_type = MatchType.DETECTED if query.objects else MatchType.TIME
        results = self._newest(candidates, match_type, limit)
        return SearchResponse(query.intent, AnswerCode.RECAP, params, results)

    def _last_seen(self, query: ParsedQuery, limit: int) -> SearchResponse:
        """Answer for the first object. The sightings know more than the saved memories."""
        name = query.objects[0]
        start, end = _bounds(query.time_range)
        seen = self._repository.last_sighting(name, start, end)
        if seen is None:
            results = self._visual(query, self._repository.candidates((), start, end), limit)
            return SearchResponse(
                query.intent, AnswerCode.NOT_SEEN, {"object": name}, results or ()
            )
        at = seen.last_seen if end is None else min(seen.last_seen, end)
        candidates = self._repository.candidates(query.objects, start, end)
        return SearchResponse(
            query.intent,
            AnswerCode.LAST_SEEN,
            {"object": name, "at": at},
            self._newest(candidates, MatchType.DETECTED, limit),
        )

    def _find(self, query: ParsedQuery, limit: int) -> SearchResponse:
        start, end = _bounds(query.time_range)
        if query.objects:
            detected = self._repository.candidates(query.objects, start, end)
            if detected:
                return SearchResponse(
                    query.intent,
                    AnswerCode.FOUND,
                    {"count": len(detected), "objects": list(query.objects)},
                    self._detected(query, detected, limit),
                )
        candidates = self._repository.candidates((), start, end)
        if not candidates:
            return SearchResponse(query.intent, AnswerCode.NO_MATCHES)
        if not query.free_text:
            return SearchResponse(
                query.intent,
                AnswerCode.FOUND,
                {"count": len(candidates), "objects": []},
                self._newest(candidates, MatchType.TIME, limit),
            )
        results = self._visual(query, candidates, limit)
        if results is None:
            # Without the encoder, a time is the only thing left to go by.
            by_time = self._newest(candidates, MatchType.TIME, limit) if query.time_range else ()
            return SearchResponse(query.intent, AnswerCode.VISUAL_UNAVAILABLE, {}, by_time)
        if query.objects:
            params = {"count": len(results), "objects": list(query.objects)}
            return SearchResponse(query.intent, AnswerCode.NOT_DETECTED, params, results)
        params = {"count": len(results)}
        return SearchResponse(query.intent, AnswerCode.VISUAL_MATCHES, params, results)

    def _newest(
        self, candidates: Sequence[Candidate], match_type: MatchType, limit: int
    ) -> tuple[SearchResult, ...]:
        return self._results([(item.event_id, None) for item in candidates], match_type, limit)

    def _detected(
        self, query: ParsedQuery, candidates: Sequence[Candidate], limit: int
    ) -> tuple[SearchResult, ...]:
        """Best match first, then the memories that have no vector yet."""
        ranked = self._rank(query.free_text, candidates, limit) or []
        found = {event_id for event_id, _ in ranked}
        rest = [(item.event_id, None) for item in candidates if item.event_id not in found]
        return self._results([*ranked, *rest], MatchType.DETECTED, limit)

    def _visual(
        self, query: ParsedQuery, candidates: Sequence[Candidate], limit: int
    ) -> tuple[SearchResult, ...] | None:
        ranked = self._rank(query.free_text, candidates, limit)
        return None if ranked is None else self._results(ranked, MatchType.VISUAL, limit)

    def _rank(
        self, text: str, candidates: Sequence[Candidate], limit: int
    ) -> list[tuple[str, float]] | None:
        """Order by similarity. Return None if the text cannot be compared with images."""
        vector = self._encode_text(text) if text else None
        if vector is None:
            return None
        events = {
            item.embedding_id: item.event_id for item in candidates if item.embedding_id is not None
        }
        # The ids come from the database, so a deleted memory cannot appear here.
        found = self._index.search(vector, limit, allowed_ids=events.keys())
        return [(events[number], score) for number, score in found]

    def _results(
        self, ranked: Sequence[tuple[str, float | None]], match_type: MatchType, limit: int
    ) -> tuple[SearchResult, ...]:
        scores = dict(ranked[:limit])
        return tuple(
            SearchResult(
                event,
                match_type,
                score := scores[event.id],
                match_type is MatchType.VISUAL and score is not None and score < self._weak_below,
            )
            for event in self._repository.get_many(list(scores))
        )


def _bounds(time_range: TimeRange | None) -> tuple[datetime | None, datetime | None]:
    return (time_range.start, time_range.end) if time_range else (None, None)
