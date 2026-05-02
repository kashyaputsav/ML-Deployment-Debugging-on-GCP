"""
utils.py - Shared Utilities
Input validation, structured logging, and request tracking helpers.
"""

import uuid
import logging
import time
from functools import wraps

logger = logging.getLogger(__name__)


def generate_request_id() -> str:
    """Generate a unique request ID for tracing."""
    return str(uuid.uuid4())[:8]


def validate_input(data: dict) -> None:
    """
    Validate raw prediction request payload.
    Raises ValueError with descriptive message on failure.

    This is the debugging layer — each check maps to a real production failure mode.
    """
    # Check 1: Key existence
    if "features" not in data:
        raise ValueError(
            "Missing required key: 'features'. "
            "Expected format: {\"features\": [float, float, float, float]}"
        )

    features = data["features"]

    # Check 2: Correct type (must be a list)
    if not isinstance(features, list):
        raise ValueError(
            f"'features' must be a list, got {type(features).__name__}. "
            "Example: {\"features\": [5.1, 3.5, 1.4, 0.2]}"
        )

    # Check 3: Correct length
    if len(features) != 4:
        raise ValueError(
            f"'features' must have exactly 4 values, got {len(features)}. "
            "Required: [sepal_length, sepal_width, petal_length, petal_width]"
        )

    # Check 4: All numeric
    for i, val in enumerate(features):
        if not isinstance(val, (int, float)):
            raise ValueError(
                f"Feature at index {i} must be numeric (int or float), "
                f"got '{val}' of type {type(val).__name__}"
            )

    # Check 5: Reasonable range (domain validation)
    for i, val in enumerate(features):
        if val < 0:
            raise ValueError(f"Feature at index {i} is negative ({val}). Values must be >= 0.")
        if val > 100:
            raise ValueError(
                f"Feature at index {i} value {val} exceeds expected range (0-100). "
                "Please verify your input units."
            )


def timed(func):
    """Decorator to log function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = round((time.time() - start) * 1000, 2)
        logger.info(f"{func.__name__} completed in {elapsed}ms")
        return result
    return wrapper
