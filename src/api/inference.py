"""Download → validate → score → persist. All the work behind ``POST /predict``."""

from __future__ import annotations

import io
import ipaddress
import logging
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
import requests
from fastapi import status

from .config import settings
from .errors import ApiError

log = logging.getLogger("credit_risk_api")

TARGET_COLUMN = "default.payment.next.month"
OUTPUT_COLUMNS = [TARGET_COLUMN, "probability", "risk_level"]

_model = None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(force: bool = False):
    """Load and cache the pickled artifact. Called once at startup."""
    global _model
    if _model is None or force:
        path = settings.MODEL_PATH
        if not path.exists():
            raise RuntimeError(
                f"model artifact not found at {path}. Run `python src/train.py` "
                f"or execute data_understanding.ipynb first."
            )
        t0 = time.time()
        _model = joblib.load(path)
        log.info("loaded %s from %s in %.2fs", type(_model).__name__, path, time.time() - t0)
    return _model


def get_model():
    if _model is None:
        return load_model()
    return _model


# ---------------------------------------------------------------------------
# URL validation and download
# ---------------------------------------------------------------------------
def _assert_public_host(host: str) -> None:
    """Reject loopback / private / link-local targets unless explicitly allowed.

    Without this the endpoint is an open SSRF proxy: a caller could point
    ``inputFile`` at ``http://169.254.169.254/latest/meta-data/iam/`` and have the
    EC2 instance fetch its own IAM credentials.
    """
    if settings.ALLOW_PRIVATE_URLS:
        return
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ApiError(f"Could not resolve host '{host}': {exc}") from exc

    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ApiError(
                f"inputFile host '{host}' resolves to a non-public address ({ip}); "
                "only publicly reachable URLs are accepted.",
                status.HTTP_403_FORBIDDEN,
            )


def validate_url(url: str) -> str:
    try:
        parsed = urlparse(url)
    except Exception as exc:
        raise ApiError(f"inputFile is not a parseable URL: {exc}") from exc

    if parsed.scheme not in ("http", "https"):
        raise ApiError(
            f"inputFile must be an http(s) URL (got scheme '{parsed.scheme or 'none'}')."
        )
    if not parsed.netloc:
        raise ApiError("inputFile is missing a host component.")
    _assert_public_host(parsed.hostname or "")
    return url


def download_csv(url: str) -> bytes:
    """Stream the CSV down, enforcing a byte cap so a huge file cannot OOM us."""
    try:
        resp = requests.get(
            url,
            timeout=settings.DOWNLOAD_TIMEOUT,
            stream=True,
            headers={"User-Agent": "credit-risk-api/1.0"},
        )
    except requests.exceptions.Timeout as exc:
        raise ApiError(
            f"Timed out after {settings.DOWNLOAD_TIMEOUT:.0f}s downloading inputFile.",
            status.HTTP_504_GATEWAY_TIMEOUT,
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise ApiError(f"Could not download inputFile: {exc}") from exc

    with resp:
        if resp.status_code != 200:
            raise ApiError(
                f"inputFile returned HTTP {resp.status_code} — the URL must be publicly "
                "readable.",
                status.HTTP_400_BAD_REQUEST,
            )

        declared = resp.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > settings.MAX_DOWNLOAD_BYTES:
            raise ApiError(
                f"inputFile is {int(declared)} bytes, over the "
                f"{settings.MAX_DOWNLOAD_BYTES} byte limit.",
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            )

        buf = bytearray()
        for chunk in resp.iter_content(chunk_size=1 << 16):
            buf.extend(chunk)
            if len(buf) > settings.MAX_DOWNLOAD_BYTES:
                raise ApiError(
                    f"inputFile exceeds the {settings.MAX_DOWNLOAD_BYTES} byte limit.",
                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                )

    if not buf:
        raise ApiError("inputFile is empty (zero bytes).")
    return bytes(buf)


# ---------------------------------------------------------------------------
# Parsing and validation
# ---------------------------------------------------------------------------
def parse_csv(raw: bytes) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding, skipinitialspace=True)
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ApiError("inputFile contains no CSV data (no header row found).") from exc
        except pd.errors.ParserError as exc:
            raise ApiError(f"inputFile is not valid CSV: {exc}") from exc
        except Exception as exc:  # pragma: no cover - defensive
            raise ApiError(f"Could not read inputFile as CSV: {exc}") from exc
    raise ApiError(f"Could not decode inputFile as text: {last_error}")


def validate_columns(df: pd.DataFrame) -> list[str]:
    """Check the frame looks like credit-risk input; return any missing columns.

    Policy: reject outright only if the file is clearly not the expected dataset.
    A file that is merely *incomplete* is still scored — the artifact handles NaN —
    and the missing columns are reported back as a warning. That keeps the endpoint
    robust to partial inputs without silently accepting an unrelated CSV.
    """
    from credit_risk_model import RAW_FEATURES

    present = [c for c in RAW_FEATURES if c in df.columns]
    missing = [c for c in RAW_FEATURES if c not in df.columns]

    if not present:
        raise ApiError(
            "inputFile does not contain any of the expected feature columns "
            f"({', '.join(RAW_FEATURES[:6])}, …). Check that the correct file was supplied."
        )
    if len(present) < len(RAW_FEATURES) / 2:
        raise ApiError(
            f"inputFile is missing {len(missing)} of {len(RAW_FEATURES)} required feature "
            f"columns: {', '.join(missing[:10])}"
            + (" …" if len(missing) > 10 else "")
        )
    return missing


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Append prediction columns to the input frame, preserving row order."""
    model = get_model()

    # If the caller happened to include a label column, our prediction replaces it
    # rather than producing a duplicate column name in the output.
    features = df.drop(columns=[c for c in OUTPUT_COLUMNS if c in df.columns], errors="ignore")

    try:
        scored = model.score_frame(features)
    except Exception as exc:
        raise ApiError(
            f"Model failed to score the supplied rows: {type(exc).__name__}: {exc}",
            status.HTTP_422_UNPROCESSABLE_ENTITY,
        ) from exc

    out = df.drop(columns=[c for c in OUTPUT_COLUMNS if c in df.columns], errors="ignore").copy()
    for col in OUTPUT_COLUMNS:
        out[col] = scored[col].to_numpy()

    if len(out) != len(df):
        raise ApiError(  # pragma: no cover - invariant guard
            "Internal row-count mismatch between input and predictions.",
            status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    return out


# ---------------------------------------------------------------------------
# Output persistence
# ---------------------------------------------------------------------------
def _sweep_old_outputs() -> None:
    """Best-effort cleanup so the disk cannot fill up over a long evaluation."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=settings.OUTPUT_RETENTION_HOURS)
    try:
        for path in settings.OUTPUT_DIR.glob("predictions_*.csv"):
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            if mtime < cutoff:
                path.unlink(missing_ok=True)
    except OSError:  # pragma: no cover - never let cleanup break a request
        log.warning("output sweep failed", exc_info=True)


def write_output(df: pd.DataFrame) -> tuple[str, str]:
    """Persist predictions to disk; return ``(filename, timestamp)``."""
    _sweep_old_outputs()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"predictions_{timestamp}_{uuid.uuid4().hex[:8]}.csv"
    path: Path = settings.OUTPUT_DIR / filename
    try:
        df.to_csv(path, index=False)
    except OSError as exc:
        raise ApiError(
            f"Could not write the output file: {exc}", status.HTTP_500_INTERNAL_SERVER_ERROR
        ) from exc
    return filename, timestamp
