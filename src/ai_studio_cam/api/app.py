"""Creates the web application and the server that runs it."""

import logging
import mimetypes
import socket
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from ai_studio_cam import __version__
from ai_studio_cam.api.routes import health, router
from ai_studio_cam.api.schemas import live_message_schemas
from ai_studio_cam.api.security import LocalOnly
from ai_studio_cam.domain.errors import AiscError, InvalidRequest, NotFound, PortInUse
from ai_studio_cam.runtime.studio import Studio

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
_STATUS = {
    "not_found": 404,
    "memory_disabled": 409,
    "camera_unavailable": 409,
    "voice_not_installed": 409,
    "invalid_request": 422,
    "invalid_setting": 422,
    "memory_busy": 503,
    "storage_unavailable": 503,
    "storage_damaged": 503,
    "storage_full": 507,
}


def create_app(studio: Studio, port: int, web: Path | None = None) -> FastAPI:
    """Create the app. ``web`` is the folder with the built web interface."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await run_in_threadpool(studio.start)
        try:
            yield
        finally:
            await run_in_threadpool(studio.stop)

    # The built-in documentation pages load scripts from the internet, so they are off.
    app = FastAPI(
        title="AI Studio Cam",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
    )
    app.state.studio = studio
    app.openapi = lambda: openapi_schema(app)  # type: ignore[method-assign]
    app.include_router(health)
    app.include_router(router)
    _serve_web(app, web)
    app.add_middleware(LocalOnly, port=port)
    app.add_exception_handler(AiscError, _app_error)
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(Exception, _unexpected_error)
    return app


def _serve_web(app: FastAPI, web: Path | None) -> None:
    if web is None:
        text = (
            "The web interface is not built yet. "
            "In the folder named web, run npm ci and then npm run build.\n"
        )
        app.add_api_route("/", lambda: PlainTextResponse(text), include_in_schema=False)
        return
    # On Windows, other programs can change this type in the registry. Browsers refuse to
    # run a script that is sent as plain text.
    mimetypes.add_type("text/javascript", ".js")
    # Last, because it matches every path.
    app.mount("/", StaticFiles(directory=web, html=True), name="web")


def openapi_schema(app: FastAPI) -> dict[str, Any]:
    schema = FastAPI.openapi(app)
    schema["components"]["schemas"] |= live_message_schemas()
    return schema


def _error(status: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse({"code": code, "detail": detail}, status)


def _app_error(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, AiscError)
    return _error(_STATUS.get(error.code, 500), error.code, str(error))


def _invalid_request(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, RequestValidationError)
    # Without the input, which may be something private that the user typed.
    problems = "; ".join(
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()
    )
    return _error(422, InvalidRequest.code, problems)


def _http_error(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, HTTPException)
    code = NotFound.code if error.status_code == 404 else InvalidRequest.code
    return _error(error.status_code, code, error.detail)


def _unexpected_error(request: Request, error: Exception) -> JSONResponse:
    return _error(500, AiscError.code, "something went wrong, see the log file")


def open_socket(port: int) -> socket.socket:
    """Listen on this computer only. There is deliberately no setting for the address."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sys.platform == "win32":
        # Otherwise another program could take over the same port.
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind((HOST, port))
        listener.listen()
    except OSError as error:
        listener.close()
        raise PortInUse(f"port {port} is not available, choose another AISC_PORT") from error
    return listener


class Server(uvicorn.Server):
    def __init__(
        self,
        app: FastAPI,
        listener: socket.socket,
        on_started: Callable[[], None] = lambda: None,
    ) -> None:
        # Requests are not logged, because their addresses can contain what is searched for.
        super().__init__(
            uvicorn.Config(
                app,
                log_config=None,
                access_log=False,
                server_header=False,
                proxy_headers=False,
                # The video and the live updates never end on their own.
                timeout_graceful_shutdown=2,
            )
        )
        self._listener = listener
        self.on_started = on_started

    def run(self, sockets: list[socket.socket] | None = None) -> None:
        super().run(sockets or [self._listener])

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets)
        if self.started:
            self.on_started()


def web_folder() -> Path | None:
    """Return the built web app, if there is one."""
    folder = Path(__file__).resolve().parents[3] / "web" / "dist"
    return folder if (folder / "index.html").is_file() else None
