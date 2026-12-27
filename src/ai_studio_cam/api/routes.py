"""The endpoints. Plain functions run in worker threads, so none blocks the event loop."""

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

import cv2
from fastapi import APIRouter, Depends, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from ai_studio_cam.api.live import Changes
from ai_studio_cam.api.schemas import Status, frame_message
from ai_studio_cam.domain.types import ComponentState, Image
from ai_studio_cam.runtime.studio import Studio

BOUNDARY = "frame"
STREAM_QUALITY = 80


def get_studio(request: Request) -> Studio:
    studio: Studio = request.app.state.studio
    return studio


type StudioDep = Annotated[Studio, Depends(get_studio)]

health = APIRouter()
router = APIRouter(prefix="/api/v1")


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
                yield b"Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data)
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
            await websocket.send_json({"type": "status", "status": status.model_dump(mode="json")})
        view = studio.view()
        if view is not None and view.frame.frame_id != last_id:
            last_id = view.frame.frame_id
            await websocket.send_json(frame_message(view).model_dump(mode="json"))
        await changes.wait()


@router.delete("/memories/{memory_id}", status_code=204, response_class=Response)
def delete_memory(memory_id: str, studio: StudioDep) -> None:
    studio.memory.delete_event(memory_id)
