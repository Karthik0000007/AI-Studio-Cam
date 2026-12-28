"""What the API accepts and returns. The web app's types are generated from this."""

from datetime import datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ai_studio_cam.domain.types import (
    ComponentState,
    Detection,
    EventReason,
    FrameResult,
    MemoryEvent,
)
from ai_studio_cam.runtime.studio import SessionState, Studio
from ai_studio_cam.search.parser import Intent
from ai_studio_cam.search.service import AnswerCode, MatchType, SearchResponse
from ai_studio_cam.voice.intents import VoiceAction


class ErrorInfo(BaseModel):
    code: str
    detail: str


class ComponentInfo(BaseModel):
    name: str
    state: ComponentState
    code: str | None
    detail: str | None
    since: datetime


class Status(BaseModel):
    session: SessionState
    saving: bool
    """Whether something that appears now would be saved."""
    components: list[ComponentInfo]

    @classmethod
    def of(cls, studio: Studio) -> Self:
        return cls(
            session=studio.session,
            saving=studio.is_saving,
            components=[
                ComponentInfo.model_validate(status, from_attributes=True)
                for status in studio.statuses()
            ],
        )


class DetectionInfo(BaseModel):
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]
    """Left, top, right and bottom, in pixels of the picture."""

    @classmethod
    def of(cls, found: Detection) -> Self:
        box = found.bbox
        return cls(
            class_name=found.class_name,
            confidence=round(found.confidence, 3),
            box=(round(box.x1, 1), round(box.y1, 1), round(box.x2, 1), round(box.y2, 1)),
        )


class FrameMessage(BaseModel):
    type: Literal["frame"] = "frame"
    frame_id: int
    captured_at: datetime
    inference_ms: float
    width: int
    height: int
    detections: list[DetectionInfo]


class StatusMessage(BaseModel):
    type: Literal["status"] = "status"
    status: Status


type LiveMessage = Annotated[FrameMessage | StatusMessage, Field(discriminator="type")]


def live_message_schemas() -> dict[str, Any]:
    """OpenAPI does not describe WebSockets, so these are added to the schema by hand."""
    adapter: TypeAdapter[LiveMessage] = TypeAdapter(LiveMessage)
    schema = adapter.json_schema(ref_template="#/components/schemas/{model}", mode="serialization")
    schemas: dict[str, Any] = schema["$defs"]
    return schemas


def frame_message(result: FrameResult) -> FrameMessage:
    height, width = result.frame.image.shape[:2]
    return FrameMessage(
        frame_id=result.frame.frame_id,
        captured_at=result.frame.captured_at,
        inference_ms=round(result.inference_ms, 1),
        width=width,
        height=height,
        detections=[DetectionInfo.of(found) for found in result.detections],
    )


class Memory(BaseModel):
    id: str
    captured_at: datetime
    reason: EventReason
    width: int
    height: int
    faces_masked: int
    detections: list[DetectionInfo]
    image_url: str

    @classmethod
    def of(cls, event: MemoryEvent) -> Self:
        return cls(
            id=event.id,
            captured_at=event.captured_at,
            reason=event.reason,
            width=event.width,
            height=event.height,
            faces_masked=event.faces_masked,
            detections=[DetectionInfo.of(found) for found in event.detections],
            image_url=f"/api/v1/memories/{event.id}/image",
        )


class MemoryPage(BaseModel):
    items: list[Memory]
    next_cursor: str | None


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class DeleteAll(_Body):
    confirm: Literal["DELETE"]


class SearchRequest(_Body):
    text: str = Field(max_length=500)
    limit: int = Field(default=20, ge=1, le=100)


class AnswerParams(BaseModel):
    """Which of these are set depends on the answer code."""

    object: str | None = None
    at: datetime | None = None
    count: int | None = None
    objects: list[str] | None = None
    object_counts: dict[str, int] | None = None
    start: datetime | None = None
    end: datetime | None = None


class Answer(BaseModel):
    code: AnswerCode
    params: AnswerParams


class SearchResultInfo(BaseModel):
    memory: Memory
    match_type: MatchType
    score: float | None
    is_weak: bool


class SearchAnswer(BaseModel):
    intent: Intent
    answer: Answer
    results: list[SearchResultInfo]

    @classmethod
    def of(cls, response: SearchResponse) -> Self:
        return cls(
            intent=response.intent,
            answer=Answer(code=response.answer_code, params=AnswerParams(**response.answer_params)),
            results=[
                SearchResultInfo(
                    memory=Memory.of(result.event),
                    match_type=result.match_type,
                    score=result.score,
                    is_weak=result.is_weak,
                )
                for result in response.results
            ],
        )


class VoiceAnswer(BaseModel):
    transcript: str
    """What was heard. Empty if nobody spoke."""
    action: VoiceAction
    """What the app should show. The camera is already paused, but nothing is ever deleted."""
    search: SearchAnswer | None
    """Only for the action "search"."""


class Preferences(BaseModel):
    memory_enabled: bool
    face_masking: bool
    retention_days: int
    max_storage_mb: int
    timezone: str | None
    """None means the time zone of the computer."""
    locale: Literal["en", "ja"]


class PreferencesChange(_Body):
    """Only what is present is changed."""

    memory_enabled: bool = False
    face_masking: bool = True
    retention_days: int = Field(default=7, gt=0, le=36500)
    max_storage_mb: int = Field(default=2048, gt=0)
    timezone: str | None = None
    locale: Literal["en", "ja"] = "en"


class StorageInfo(BaseModel):
    folder: str
    memories: int
    bytes: int


class SettingsInfo(BaseModel):
    preferences: Preferences
    storage: StorageInfo | None
    """None if the memories cannot be read."""
