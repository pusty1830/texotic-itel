"""FastAPI application implementing the inference contract (spec §7).

    POST /predict        {"inputFile": "https://.../credit_risk.csv"}
    GET  /files/{name}   serves the generated prediction CSV
    GET  /health         liveness + readiness probe
"""

from __future__ import annotations

import logging
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# The artifact module lives at the repository root and must be importable for the
# pickle to resolve `credit_risk_model.CreditRiskModel`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from .config import settings  # noqa: E402
from .errors import ApiError, register_error_handlers  # noqa: E402
from .inference import (  # noqa: E402
    download_csv,
    load_model,
    parse_csv,
    score_dataframe,
    validate_columns,
    validate_url,
    write_output,
)
from .schemas import PredictRequest, PredictResponse  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
log = logging.getLogger("credit_risk_api")

_SAFE_NAME = re.compile(r"^predictions_[0-9_]+_[0-9a-f]{8}\.csv$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model at startup, not on first request: a cold model load inside
    # the first /predict would blow the response-time budget during evaluation.
    try:
        load_model()
    except Exception:
        log.exception("model failed to load at startup; /predict will return 503")
    yield


app = FastAPI(
    title=settings.APP_TITLE,
    version=settings.APP_VERSION,
    description="Predicts credit-card default on the next payment from customer "
    "credit standing, demographics and recent billing/repayment activity.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
register_error_handlers(app)


def _base_url(request: Request) -> str:
    """Public base URL for building the outputFile link.

    Prefers the configured value; otherwise derives it from the request, which works
    behind nginx provided uvicorn runs with ``--proxy-headers``.
    """
    if settings.PUBLIC_BASE_URL:
        return settings.PUBLIC_BASE_URL.rstrip("/")
    return str(request.base_url).rstrip("/")


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "data": {
            "service": settings.APP_TITLE,
            "version": settings.APP_VERSION,
            "endpoints": {
                "predict": "POST /predict",
                "health": "GET /health",
                "docs": "GET /docs",
            },
            "requestExample": {"inputFile": "https://example.com/credit_risk.csv"},
        },
        "message": "Service is running",
        "status": "success",
    }


@app.get("/health", tags=["meta"])
def health() -> JSONResponse:
    from .inference import _model

    ready = _model is not None
    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "data": {
                "modelLoaded": ready,
                "threshold": getattr(_model, "threshold", None),
            },
            "message": "healthy" if ready else "model not loaded",
            "status": "success" if ready else "error",
        },
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["inference"],
    summary="Score every row of a remote CSV and return a URL to the predictions",
)
def predict(payload: PredictRequest, request: Request) -> JSONResponse:
    t0 = time.time()

    url = validate_url(payload.input_file)
    log.info("scoring request for %s", url)

    raw = download_csv(url)
    df = parse_csv(raw)

    if len(df.columns) == 0:
        raise ApiError("inputFile has no columns.")
    if len(df) > settings.MAX_ROWS:
        raise ApiError(
            f"inputFile has {len(df)} rows, over the {settings.MAX_ROWS} row limit.",
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        )

    missing = validate_columns(df)
    scored = score_dataframe(df)  # zero-row input yields a header-only output
    filename, timestamp = write_output(scored)

    if missing:
        # Still a success — the artifact tolerates NaN. Recorded here rather than in
        # the response, which must match §7.2 byte for byte.
        log.warning(
            "%d feature column(s) absent from inputFile, treated as missing: %s",
            len(missing),
            ", ".join(missing),
        )

    elapsed = time.time() - t0
    log.info("scored %d rows in %.2fs -> %s", len(scored), elapsed, filename)

    # Response body is exactly the §7.2 schema: data.outputFile, data.timestamp,
    # message, status. Nothing else.
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "data": {
                "outputFile": f"{_base_url(request)}/files/{filename}",
                "timestamp": timestamp,
            },
            "message": "Predictions generated successfully",
            "status": "success",
        },
    )


@app.get("/files/{filename}", tags=["inference"], summary="Download a prediction CSV")
def get_file(filename: str) -> FileResponse:
    # Pattern match rather than sanitise: the names are ours, so anything that does
    # not match the exact generated shape is rejected, which also closes off
    # path traversal (../) outright.
    if not _SAFE_NAME.match(filename):
        raise ApiError("Unknown output file.", status.HTTP_404_NOT_FOUND)

    path = settings.OUTPUT_DIR / filename
    if not path.is_file():
        raise ApiError(
            "Output file not found or expired.", status.HTTP_404_NOT_FOUND
        )
    return FileResponse(path, media_type="text/csv", filename=filename)
