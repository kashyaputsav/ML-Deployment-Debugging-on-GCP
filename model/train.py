"""
train.py - Model Training Pipeline
Trains a RandomForestClassifier on the Iris dataset and saves the model artifact.
"""

import os
import json
import joblib
import logging
from datetime import datetime
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def train():
    logger.info("Loading Iris dataset...")
    data = load_iris()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    logger.info("Training RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=data.target_names)

    logger.info(f"Model accuracy: {accuracy:.4f}")
    logger.info(f"Classification Report:\n{report}")

    os.makedirs("model", exist_ok=True)
    model_path = "model/model.pkl"
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")

    metadata = {
        "trained_at": datetime.now().isoformat(),
        "accuracy": round(accuracy, 4),
        "n_estimators": 100,
        "feature_names": list(data.feature_names),
        "target_names": list(data.target_names),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }
    with open("model/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Training complete. Metadata saved to model/metadata.json")
    return accuracy


if __name__ == "__main__":
    train()
