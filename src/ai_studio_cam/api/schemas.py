"""What the API accepts and returns. The web app's types are generated from this."""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel

from ai_studio_cam.domain.types import ComponentState, Detection, FrameResult
from ai_studio_cam.runtime.studio import SessionState, Studio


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
