"""
schemas.py - Request/Response Pydantic Models
Enforces strict input validation with clear error messages.
"""

from typing import List
from pydantic import BaseModel, field_validator


class PredictRequest(BaseModel):
    features: List[float]

    @field_validator("features")
    @classmethod
    def validate_features(cls, v):
        if len(v) != 4:
            raise ValueError(
                f"Expected 4 features (sepal_length, sepal_width, petal_length, petal_width), got {len(v)}"
            )
        for i, val in enumerate(v):
            if val < 0:
                raise ValueError(f"Feature at index {i} cannot be negative: {val}")
            if val > 100:
                raise ValueError(f"Feature at index {i} seems out of range: {val}")
        return v


class PredictResponse(BaseModel):
    prediction: int
    label: str
    confidence: float
    request_id: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    uptime_seconds: float
    version: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str
