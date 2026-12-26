"""Refuses request bodies that are too large, while they arrive.

FastAPI reads the whole body before it checks the login, so anyone could otherwise fill the memory
or the disk. Traefik can limit the size too, but only by buffering, which would hold back the answer
stream.
"""

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

UPLOAD_PATH = "/api/documents"
# Everything that is not an upload is a short JSON object. The form around a file fits in it too.
MAX_JSON_BYTES = 64 * 1024

# Browsers read the reply only after they have sent everything, so a body that is a little too large
# is received and thrown away. Beyond this size the connection just breaks.
MAX_DISCARDED_BYTES = 200 * 1024 * 1024

_TOO_LARGE = "The request is too large"


class BodySizeLimit:
    def __init__(self, app: ASGIApp, max_upload_bytes: int) -> None:
        self._app = app
        self._max_upload_bytes = max_upload_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        is_upload = scope["path"].rstrip("/") == UPLOAD_PATH
        limit = MAX_JSON_BYTES + (self._max_upload_bytes if is_upload else 0)

        announced = Headers(scope=scope).get("content-length", "")
        if announced.isdecimal() and int(announced) > limit:
            if int(announced) <= MAX_DISCARDED_BYTES:
                await _discard_body(receive)
            await JSONResponse({"detail": _TOO_LARGE}, 413)(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            # The announced size may be missing, so the bytes are counted as well.
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, _TOO_LARGE)
            return message

        await self._app(scope, limited_receive, send)


async def _discard_body(receive: Receive) -> None:
    while (await receive()).get("more_body", False):
        pass
