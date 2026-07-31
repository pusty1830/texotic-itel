"""Runtime configuration, driven entirely by environment variables.

Every value has a working default so the service runs with no configuration at all;
production overrides are supplied via the systemd unit's ``Environment=`` lines.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]

# Load .env from the project root. `override=False` is deliberate: a real environment
# variable always beats the file, so systemd's `Environment=` lines and one-off
# `VAR=x uvicorn ...` invocations still win over a stale committed default.
load_dotenv(ROOT / ".env", override=False)


def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    """Process-wide settings resolved once at import time."""

    #: Where the pickled artifact lives.
    MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", ROOT / "model.pkl"))

    #: Directory the generated prediction CSVs are written to and served from.
    OUTPUT_DIR: Path = Path(os.getenv("OUTPUT_DIR", ROOT / "outputs"))

    #: Public base URL of this service, used to build the ``outputFile`` link.
    #: Leave unset to derive it from the incoming request (works behind nginx
    #: as long as uvicorn runs with ``--proxy-headers``).
    PUBLIC_BASE_URL: str | None = os.getenv("PUBLIC_BASE_URL") or None

    #: Hard limits on the download, so a hostile or mistyped URL cannot exhaust
    #: memory or hang a worker forever.
    DOWNLOAD_TIMEOUT: float = float(os.getenv("DOWNLOAD_TIMEOUT", "60"))
    MAX_DOWNLOAD_BYTES: int = int(os.getenv("MAX_DOWNLOAD_BYTES", str(256 * 1024 * 1024)))
    MAX_ROWS: int = int(os.getenv("MAX_ROWS", "1000000"))

    #: Block requests to loopback / private / link-local addresses. Defaults to
    #: blocking: the service is publicly exposed, and without this anyone could
    #: POST ``http://169.254.169.254/...`` and have the server fetch the EC2
    #: instance-metadata endpoint (IAM credentials) on their behalf — a textbook
    #: SSRF. Set ALLOW_PRIVATE_URLS=1 only for local testing.
    ALLOW_PRIVATE_URLS: bool = _flag("ALLOW_PRIVATE_URLS", False)

    #: Retention for generated CSVs; files older than this are swept lazily.
    OUTPUT_RETENTION_HOURS: float = float(os.getenv("OUTPUT_RETENTION_HOURS", "72"))

    APP_TITLE = "Intelligent Credit Risk Assessment API"
    APP_VERSION = "1.0.0"


settings = Settings()
settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
