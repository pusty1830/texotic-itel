"""Request and response models for the inference contract (spec §7)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictRequest(BaseModel):
    """``POST /predict`` body: ``{"inputFile": "https://.../credit_risk.csv"}``."""

    # Accept the documented camelCase name plus the obvious variants, so a
    # slightly-off client payload still scores instead of 422-ing.
    model_config = ConfigDict(populate_by_name=True, extra="ignore", str_strip_whitespace=True)

    input_file: str = Field(
        ...,
        alias="inputFile",
        validation_alias="inputFile",
        description="Publicly accessible HTTP(S) URL of the input CSV.",
    )

    @field_validator("input_file")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("inputFile must be a non-empty string URL")
        return v.strip()


class PredictData(BaseModel):
    """§7.2 defines exactly these two keys — do not add more.

    The spec opens with "Submissions that do not follow this specification cannot be
    scored", and §9.1 scores format validation against §7.2 literally. Anything extra
    (row counts, timings, warnings) goes to the server log, never into the response.
    """

    outputFile: str
    timestamp: str


class PredictResponse(BaseModel):
    """Success envelope exactly as specified in §7.2."""

    data: PredictData
    message: str = "Predictions generated successfully"
    status: str = "success"


class ErrorResponse(BaseModel):
    """Error envelope, deliberately mirroring the success shape."""

    data: Any | None = None
    message: str
    status: str = "error"
