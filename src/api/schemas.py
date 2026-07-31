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
    outputFile: str
    timestamp: str
    rowCount: int | None = None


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
