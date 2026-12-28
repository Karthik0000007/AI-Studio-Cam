"""The endpoints. Plain functions run in worker threads, so none blocks the event loop."""

import asyncio
import base64
import binascii
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, Depends, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import AwareDatetime
from starlette.concurrency import run_in_threadpool

from ai_studio_cam.api.export import export
from ai_studio_cam.api.live import Changes
from ai_studio_cam.api.metrics import CONTENT_TYPE, metrics
from ai_studio_cam.api.schemas import (
    DeleteAll,
    ErrorInfo,
    Memory,
    MemoryPage,
    Preferences,
    PreferencesChange,
    SearchAnswer,
    SearchRequest,
    SettingsInfo,
    Status,
    StatusMessage,
    StorageInfo,
    VoiceAnswer,
    frame_message,
)
from ai_studio_cam.domain.errors import AiscError, InvalidRequest
from ai_studio_cam.domain.types import ComponentState, Image, MemoryEvent
from ai_studio_cam.runtime.studio import Studio
from ai_studio_cam.voice.asr import MAX_SECONDS, SAMPLE_RATE, Language, Samples

BOUNDARY = "frame"
STREAM_QUALITY = 80
MAX_RECORDING = MAX_SECONDS * SAMPLE_RATE * 2


def get_studio(request: Request) -> Studio:
    studio: Studio = request.app.state.studio
    return studio


type StudioDep = Annotated[Studio, Depends(get_studio)]

health = APIRouter()
router = APIRouter(
    prefix="/api/v1", responses={"4XX": {"model": ErrorInfo}, "5XX": {"model": ErrorInfo}}
)


@health.get("/healthz", include_in_schema=False)
def alive() -> dict[str, str]:
    return {"status": "alive"}


@health.get("/readyz", include_in_schema=False)
def ready(studio: StudioDep) -> JSONResponse:
    # A degraded memory still opens its database. A degraded camera delivers nothing.
    enough = {"camera": {ComponentState.READY}, "detector": {ComponentState.READY}}
    enough["memory"] = {ComponentState.READY, ComponentState.DEGRADED}
    waiting = [
        status.name
        for status in studio.statuses()
        if status.name in enough and status.state not in enough[status.name]
    ]
    return JSONResponse({"ready": not waiting, "waiting_for": waiting}, 503 if waiting else 200)


@health.get("/metrics", include_in_schema=False)
def prometheus(studio: StudioDep) -> PlainTextResponse:
    return PlainTextResponse(metrics(studio), media_type=CONTENT_TYPE)


@router.post("/session/start")
def start_session(studio: StudioDep) -> Status:
    studio.start_session()
    return Status.of(studio)


@router.post("/session/pause")
def pause_session(studio: StudioDep) -> Status:
    studio.pause_session()
    return Status.of(studio)


@router.post("/session/stop")
def stop_session(studio: StudioDep) -> Status:
    studio.stop_session()
    return Status.of(studio)


@router.get("/status")
def status(studio: StudioDep) -> Status:
    return Status.of(studio)


@router.get("/stream.mjpg", response_class=StreamingResponse)
async def stream(studio: StudioDep) -> StreamingResponse:
    return StreamingResponse(
        _video(studio), media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}"
    )


async def _video(studio: Studio) -> AsyncIterator[bytes]:
    """Show the frames that were analysed, so that the boxes fit the picture."""
    last_id = None
    boundary = f"--{BOUNDARY}\r\n".encode()
    yield boundary
    with Changes(studio) as changes:
        while True:
            view = studio.view()
            if view is not None and view.frame.frame_id != last_id:
                last_id = view.frame.frame_id
                data = await run_in_threadpool(_jpeg, view.frame.image)
                yield (
                    f"Content-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n"
                    # When the picture was taken, to measure how old it is when it is shown.
                    f"X-Timestamp: {view.frame.captured_at.timestamp():.3f}\r\n\r\n"
                ).encode()
                # Browsers show a picture once they have received the boundary after it.
                yield data + b"\r\n" + boundary
            await changes.wait()


def _jpeg(image: Image) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, STREAM_QUALITY])
    if not ok:
        raise ValueError("a frame cannot be shown as JPEG")
    return encoded.tobytes()


@router.websocket("/live")
async def live(websocket: WebSocket) -> None:
    """Send every new result and every change of the status. A slow client skips results."""
    studio: Studio = websocket.app.state.studio
    await websocket.accept()
    with Changes(studio) as changes:
        sending = asyncio.create_task(_send_changes(websocket, studio, changes))
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            sending.cancel()


async def _send_changes(websocket: WebSocket, studio: Studio, changes: Changes) -> None:
    last_id, last_status = None, None
    while True:
        status = Status.of(studio)
        if status != last_status:
            last_status = status
            await websocket.send_json(StatusMessage(status=status).model_dump(mode="json"))
        view = studio.view()
        if view is not None and view.frame.frame_id != last_id:
            last_id = view.frame.frame_id
            await websocket.send_json(frame_message(view).model_dump(mode="json"))
        await changes.wait()


@router.post("/snapshots", status_code=201)
def save_snapshot(studio: StudioDep) -> Memory:
    return Memory.of(studio.snapshot())


@router.get("/memories")
def list_memories(
    studio: StudioDep,
    cursor: str | None = None,
    object_name: Annotated[str | None, Query(alias="object")] = None,
    start: Annotated[AwareDatetime | None, Query(alias="from")] = None,
    end: Annotated[AwareDatetime | None, Query(alias="to")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> MemoryPage:
    """Newest first. ``from`` is included and ``to`` is not."""
    events = studio.repository.page(
        limit + 1,  # one more than asked for, to know whether there is another page
        objects=[object_name] if object_name else [],
        start=start,
        end=end,
        before=_read_cursor(cursor) if cursor else None,
    )
    more = len(events) > limit
    return MemoryPage(
        items=[Memory.of(event) for event in events[:limit]],
        next_cursor=_cursor(events[limit - 1]) if more else None,
    )


def _cursor(event: MemoryEvent) -> str:
    return base64.urlsafe_b64encode(f"{event.captured_at.isoformat()}|{event.id}".encode()).decode()


def _read_cursor(cursor: str) -> tuple[datetime, str]:
    try:
        time, _, event_id = base64.urlsafe_b64decode(cursor).decode().partition("|")
        return datetime.fromisoformat(time).astimezone(UTC), event_id
    except (binascii.Error, ValueError, OverflowError):
        raise InvalidRequest("query.cursor: not a cursor from an earlier answer") from None


@router.delete("/memories", status_code=204, response_class=Response)
def delete_memories(body: DeleteAll, studio: StudioDep) -> None:
    studio.memory.delete_all()


@router.get("/memories/{memory_id}")
def get_memory(memory_id: str, studio: StudioDep) -> Memory:
    return Memory.of(studio.repository.get(memory_id))


@router.get("/memories/{memory_id}/image", response_class=Response)
def get_image(memory_id: str, studio: StudioDep) -> Response:
    event = studio.repository.get(memory_id)
    return Response(studio.store.open(event.image_path), media_type="image/jpeg")


@router.delete("/memories/{memory_id}", status_code=204, response_class=Response)
def delete_memory(memory_id: str, studio: StudioDep) -> None:
    studio.memory.delete_event(memory_id)


@router.post("/search")
def search(body: SearchRequest, studio: StudioDep) -> SearchAnswer:
    """A POST request, so that the text never appears in an address or a log."""
    return SearchAnswer.of(studio.search.query(body.text, body.limit))


@router.post(
    "/voice",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
            },
        }
    },
)
async def ask_by_voice(request: Request, language: Language, studio: StudioDep) -> VoiceAnswer:
    """Take a recording: one channel, 16,000 values per second, 16 bits, little-endian."""
    recording = bytearray()
    async for part in request.stream():
        recording += part
        if len(recording) > MAX_RECORDING:
            raise InvalidRequest(f"body: more than {MAX_SECONDS} seconds")
    if len(recording) % 2:
        raise InvalidRequest("body: not made of 16-bit values")
    samples = np.frombuffer(recording, "<i2").astype(np.float32) / np.float32(32768)
    return await run_in_threadpool(_answer_voice, studio, samples, language)


def _answer_voice(studio: Studio, samples: Samples, language: Language) -> VoiceAnswer:
    transcript, action, response = studio.ask_by_voice(samples, language)
    search = None if response is None else SearchAnswer.of(response)
    return VoiceAnswer(transcript=transcript, action=action, search=search)


@router.get("/settings")
def get_settings(studio: StudioDep) -> SettingsInfo:
    try:
        storage = StorageInfo(
            folder=str(studio.settings.data_dir),
            memories=studio.repository.count(),
            bytes=studio.repository.storage_bytes(),
        )
    except AiscError:
        storage = None
    preferences = Preferences.model_validate(studio.settings, from_attributes=True)
    return SettingsInfo(preferences=preferences, storage=storage)


@router.patch("/settings")
def change_settings(body: PreferencesChange, studio: StudioDep) -> SettingsInfo:
    studio.change_settings(body.model_dump(exclude_unset=True))
    return get_settings(studio)


@router.get("/export", response_class=StreamingResponse)
def export_memories(studio: StudioDep) -> StreamingResponse:
    name = f"ai-studio-cam-{datetime.now(UTC):%Y%m%d}.zip"
    headers = {"Content-Disposition": f'attachment; filename="{name}"'}
    return StreamingResponse(export(studio), media_type="application/zip", headers=headers)
