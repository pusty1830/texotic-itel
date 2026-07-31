"""Error types and handlers producing a consistent JSON envelope.

Every failure path — validation, client error, and unexpected crash — returns the
same ``{"data": null, "message": ..., "status": "error"}`` shape with a meaningful
HTTP status, so the service never answers a bad request with a bare 500 traceback.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("credit_risk_api")


class ApiError(Exception):
    """A client-facing failure with a specific status code and message."""

    def __init__(self, message: str, status_code: int = status.HTTP_400_BAD_REQUEST):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _envelope(message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"data": None, "message": message, "status": "error"},
    )


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        log.warning("client error (%s): %s", exc.status_code, exc.message)
        return _envelope(exc.message, exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Flatten pydantic's nested detail into one readable sentence, and report
        # 400 rather than FastAPI's default 422 — a malformed body is a bad request.
        details = []
        for err in jsonable_encoder(exc.errors()):
            loc = ".".join(str(p) for p in err.get("loc", []) if p not in ("body",))
            details.append(f"{loc or 'body'}: {err.get('msg', 'invalid')}")
        message = "Invalid request body. " + "; ".join(details[:5])
        if "inputFile" not in message:
            message += ". Expected JSON of the form {\"inputFile\": \"https://.../file.csv\"}"
        log.warning("validation error: %s", message)
        return _envelope(message, status.HTTP_400_BAD_REQUEST)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _envelope(str(exc.detail), exc.status_code)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        # Log the traceback server-side, return a generic message to the client.
        log.exception("unhandled error during request")
        return _envelope(
            f"Internal error while processing the request: {type(exc).__name__}",
            status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
