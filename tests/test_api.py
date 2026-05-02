"""
test_api.py - Full API Test Suite
Covers: health probes, happy path, failure modes, metrics, and regression.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

if not Path("model/model.pkl").exists():
    import subprocess
    subprocess.run([sys.executable, "model/train.py"], check=True)

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app, raise_server_exceptions=False)


# ── GCP Health Probes ──────────────────────────────────────────────────────────
class TestGCPHealthProbes:
    """
    GCP Load Balancer uses /health/live and /health/ready separately.
    These must be rock-solid — a failure here takes the instance out of rotation.
    """

    def test_liveness_probe(self):
        r = client.get("/health/live")
        assert r.status_code == 200
        assert r.json()["status"] == "alive"

    def test_readiness_probe_after_startup(self):
        """After model loads, readiness must return 200."""
        r = client.get("/health/ready")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ready"
        assert body["model_loaded"] is True

    def test_combined_health_endpoint(self):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "healthy"

    def test_health_response_has_version(self):
        r = client.get("/health/live")
        assert "version" in r.json()

    def test_health_response_has_uptime(self):
        r = client.get("/health/ready")
        assert r.json()["uptime_seconds"] >= 0


# ── Metrics Endpoint ───────────────────────────────────────────────────────────
class TestMetrics:
    def test_metrics_returns_200(self):
        r = client.get("/metrics")
        assert r.status_code == 200

    def test_metrics_records_after_requests(self):
        # Fire a few requests first
        client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        client.post("/predict", json={"features": [6.3, 2.8, 5.1, 1.5]})
        r = client.get("/metrics")
        body = r.json()
        assert "total_requests" in body
        assert body["total_requests"] > 0

    def test_metrics_has_latency_data(self):
        client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        r = client.get("/metrics")
        body = r.json()
        assert "latency" in body
        assert "predict_endpoint" in body["latency"]
        lp = body["latency"]["predict_endpoint"]
        assert "p50_ms" in lp
        assert "p95_ms" in lp
        assert "p99_ms" in lp

    def test_metrics_latency_values_are_positive(self):
        client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        r = client.get("/metrics")
        lp = r.json()["latency"]["predict_endpoint"]
        assert lp["p50_ms"] > 0
        assert lp["p99_ms"] >= lp["p50_ms"]  # p99 >= p50


# ── Happy Path ─────────────────────────────────────────────────────────────────
class TestPredict:
    def test_valid_setosa_input(self):
        r = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        assert r.status_code == 200
        body = r.json()
        assert body["label"] in ["setosa", "versicolor", "virginica"]
        assert 0.0 <= body["confidence"] <= 1.0
        assert "request_id" in body

    def test_valid_virginica_input(self):
        r = client.post("/predict", json={"features": [6.3, 2.8, 5.1, 1.5]})
        assert r.status_code == 200
        assert r.json()["prediction"] in [0, 1, 2]

    def test_response_has_x_request_id_header(self):
        r = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        assert "x-request-id" in r.headers

    def test_response_has_latency_header(self):
        r = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        assert "x-response-time-ms" in r.headers


# ── Failure Simulation (INC-001 style debugging) ──────────────────────────────
class TestFailureScenarios:
    """
    Each scenario maps to a real production failure mode.
    All are captured in logs/app.log with their request_id.
    """

    def test_missing_features_key(self):
        r = client.post("/predict", json={})
        assert r.status_code == 422

    def test_too_few_features(self):
        r = client.post("/predict", json={"features": [1.0, 2.0]})
        assert r.status_code == 422

    def test_too_many_features(self):
        r = client.post("/predict", json={"features": [1, 2, 3, 4, 5]})
        assert r.status_code == 422

    def test_non_numeric_features(self):
        r = client.post("/predict", json={"features": ["a", "b", "c", "d"]})
        assert r.status_code == 422

    def test_empty_features_list(self):
        r = client.post("/predict", json={"features": []})
        assert r.status_code == 422

    def test_negative_features(self):
        r = client.post("/predict", json={"features": [-1.0, 3.5, 1.4, 0.2]})
        assert r.status_code == 422

    def test_no_body(self):
        r = client.post("/predict")
        assert r.status_code == 422

    def test_scalar_instead_of_list(self):
        r = client.post("/predict", json={"features": 5.1})
        assert r.status_code == 422

    def test_error_response_contains_identifiable_field(self):
        r = client.post("/predict", json={})
        body = r.json()
        assert "error" in body or "detail" in body


# ── Regression: INC-001 Prevention ────────────────────────────────────────────
class TestConsistency:
    """
    These tests exist specifically to catch the training/serving skew
    described in INC-001. Without them, the bug was invisible.
    """

    def test_same_input_same_output(self):
        """RandomForest must be deterministic — catches any preprocessing skew."""
        payload = {"features": [5.1, 3.5, 1.4, 0.2]}
        r1 = client.post("/predict", json=payload)
        r2 = client.post("/predict", json=payload)
        assert r1.status_code == 200
        assert r1.json()["prediction"] == r2.json()["prediction"]
        assert r1.json()["label"] == r2.json()["label"]

    def test_setosa_prediction_is_correct(self):
        """Pin known-correct output — regression guard for model changes."""
        r = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        assert r.status_code == 200
        assert r.json()["prediction"] == 0
        assert r.json()["label"] == "setosa"

    def test_confidence_is_bounded(self):
        """Confidence must always be a valid probability."""
        r = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        assert 0.0 <= r.json()["confidence"] <= 1.0
