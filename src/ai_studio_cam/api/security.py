"""Keeps other websites away from the local server.

A page on the internet can send requests to 127.0.0.1 from the user's browser, and with DNS
rebinding it can even read the answers. So requests must name this server as their host,
and requests to the API must not come from another site.
"""

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ai_studio_cam.domain.errors import RequestRefused

API_PREFIX = "/api/"
_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'; object-src 'none'"
    ),
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


class LocalOnly:
    def __init__(self, app: ASGIApp, port: int) -> None:
        self._app = app
        self._hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self._origins = {f"http://{host}" for host in self._hosts}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self._app(scope, receive, send)
            return
        is_api = scope["path"].startswith(API_PREFIX)
        refusal = self._refusal(Headers(scope=scope), is_api)
        if refusal is None:
            await self._app(scope, receive, _with_headers(send, is_api))
        elif scope["type"] == "websocket":
            # Closing before accepting makes the server answer 403.
            await send({"type": "websocket.close", "code": 1008, "reason": refusal[1]})
        else:
            status, detail = refusal
            content = {"code": RequestRefused.code, "detail": detail}
            await JSONResponse(content, status)(scope, receive, _with_headers(send, is_api))

    def _refusal(self, headers: Headers, is_api: bool) -> tuple[int, str] | None:
        hosts = headers.getlist("host")
        if len(hosts) != 1 or hosts[0].lower() not in self._hosts:
            return 400, "this server only answers to 127.0.0.1 and localhost"
        if not is_api:
            return None
        if any(origin not in self._origins for origin in headers.getlist("origin")):
            return 403, "requests from other origins are refused"
        # "none" means that the user opened the address. "same-site" is another local port.
        if headers.get("sec-fetch-site", "none") not in ("same-origin", "none"):
            return 403, "requests from other sites are refused"
        return None


def _with_headers(send: Send, is_api: bool) -> Send:
    async def send_with_headers(message: Message) -> None:
        if message["type"] == "http.response.start":
            headers = MutableHeaders(scope=message)
            for name, value in _HEADERS.items():
                headers[name] = value
            # The files of the app may be kept, but the browser must ask if they are still new.
            headers["Cache-Control"] = "no-store" if is_api else "no-cache"
        await send(message)

    return send_with_headers
