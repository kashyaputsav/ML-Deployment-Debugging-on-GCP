"""
model.py - Model Loading & Inference
Handles model lifecycle: loading, caching, and prediction with confidence scores.
"""

import json
import logging
import numpy as np
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)

MODEL_PATH = Path("model/model.pkl")
METADATA_PATH = Path("model/metadata.json")

TARGET_NAMES = ["setosa", "versicolor", "virginica"]

_model = None
_metadata = {}


def load_model():
    """Load model from disk into memory (called once at startup)."""
    global _model, _metadata

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run `python model/train.py` first."
        )

    logger.info(f"Loading model from {MODEL_PATH}...")
    _model = joblib.load(MODEL_PATH)

    if METADATA_PATH.exists():
        with open(METADATA_PATH) as f:
            _metadata = json.load(f)
        logger.info(f"Model metadata loaded. Accuracy: {_metadata.get('accuracy', 'N/A')}")

    logger.info("Model ready.")


def get_model():
    """Return the cached model instance."""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() at startup.")
    return _model


def get_metadata():
    return _metadata


def predict(features: list) -> dict:
    """
    Run inference and return prediction + confidence score.

    Args:
        features: List of 4 floats [sepal_l, sepal_w, petal_l, petal_w]

    Returns:
        dict with prediction (int), label (str), confidence (float)
    """
    model = get_model()
    X = np.array([features])

    prediction = int(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]
    confidence = round(float(probabilities[prediction]), 4)

    label = TARGET_NAMES[prediction] if prediction < len(TARGET_NAMES) else "unknown"

    return {
        "prediction": prediction,
        "label": label,
        "confidence": confidence,
    }
