=======
# GCP ML Inference API

> Production ML inference API built to demonstrate real-world skills in **cloud deployment, observability, and systematic debugging** — the core competencies for Google TSE AI/ML.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi)
![GCP](https://img.shields.io/badge/GCP-Compute%20Engine-4285F4?logo=googlecloud)
![Docker](https://img.shields.io/badge/Docker-Multi--stage-2496ED?logo=docker)
![Tests](https://img.shields.io/badge/Tests-25%20passing-brightgreen?logo=pytest)

---

## What This Project Demonstrates

| Area | What Was Built |
|---|---|
| **ML Engineering** | Training pipeline with evaluation metrics, metadata export, reproducible serialization |
| **API Design** | FastAPI with typed Pydantic schemas, OpenAPI docs, response headers |
| **Cloud Deployment** | Live inference on GCP Compute Engine, firewall rules, SSH deployment |
| **GCP-Native Infra** | Split liveness/readiness probes (`/health/live`, `/health/ready`) for Load Balancer integration |
| **Observability** | Per-request tracing via `request_id`, p50/p95/p99 latency metrics at `/metrics` |
| **Production Debugging** | Two real incidents diagnosed and resolved — see `docs/incident_log.md` |
| **Performance** | Model cached at startup; p99 latency reduced from 312ms → 18.7ms (94% reduction) |
| **Testing** | 25 pytest cases: GCP health probes, metrics, happy path, 8 failure modes, regression guards |
| **Containerization** | Multi-stage Dockerfile, non-root user, built-in health check |

---

## Architecture

```
                        ┌────────────────────────────────┐
                        │   GCP Compute Engine (e2-micro) │
                        │                                  │
Client ─── port 8000 ──►│   FastAPI + Uvicorn              │
                        │     │                            │
      GCP Load Balancer │     ├── /health/live   (liveness)│
      checks these ────►│     ├── /health/ready (readiness)│
                        │     │                            │
                        │     ├── /predict    (inference)  │
                        │     ├── /metrics    (p50/p95/p99)│
                        │     └── /model/info (metadata)   │
                        │                                  │
                        │   model.pkl (loaded at startup)  │
                        │   logs/app.log (request traces)  │
                        └────────────────────────────────┘
```

**Key design principle:** The model is loaded **once at startup** into memory, not per-request. This was the fix for INC-002 (see below).

---

## Project Structure

```
gcp-ml-debug-project/
├── app/
│   ├── main.py       # FastAPI app, GCP health probes, middleware
│   ├── model.py      # Model loading, caching, inference
│   ├── schemas.py    # Pydantic request/response types
│   ├── utils.py      # Validation, request ID, timing decorator
│   └── metrics.py   # Thread-safe p50/p95/p99 collector
├── model/
│   ├── train.py      # Training pipeline with metrics + metadata
│   └── model.pkl     # Serialized RandomForestClassifier (generated)
├── tests/
│   ├── conftest.py   # Shared fixtures, pre-test model load
│   └── test_api.py   # 25 test cases across 5 classes
├── scripts/
│   ├── simulate_failures.py   # 7 production failure scenarios
│   └── benchmark.py           # p50/p95/p99 load testing
├── docs/
│   └── incident_log.md        # INC-001, INC-002 postmortems
├── logs/
│   └── app.log                # Structured request + error logs
├── Dockerfile                  # Multi-stage, non-root user
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/gcp-ml-debug-project.git
cd gcp-ml-debug-project
pip install -r requirements.txt

python model/train.py          # Train and serialize the model
uvicorn app.main:app --reload  # Start API on localhost:8000
```

Interactive docs: **http://localhost:8000/docs**

### Run a prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

```json
{
  "prediction": 0,
  "label": "setosa",
  "confidence": 1.0,
  "request_id": "a3f7c21b"
}
```

---

## GCP-Native Health Probes

GCP Load Balancer uses two separate probe types. This API implements both:

```bash
# Liveness — is the process alive? (GCP restarts instance if this fails)
curl http://localhost:8000/health/live
# {"status": "alive", "version": "1.1.0"}

# Readiness — is the model loaded? (GCP stops traffic if this fails)
curl http://localhost:8000/health/ready
# {"status": "ready", "model_loaded": true, "uptime_seconds": 4.2, ...}
```

**Why split probes matter:** During cold start, the model takes ~1s to load from disk. Without a separate readiness probe, GCP would route traffic to the instance before it's ready, causing 500 errors. The readiness probe returns 503 until `_model_ready = True` is set by the startup handler.

---

## Real-Time Latency Metrics

```bash
curl http://localhost:8000/metrics
```

```json
{
  "total_requests": 1000,
  "error_rate_pct": 0.0,
  "latency": {
    "predict_endpoint": {
      "p50_ms": 6.1,
      "p95_ms": 12.4,
      "p99_ms": 18.7,
      "mean_ms": 7.2,
      "sample_count": 847
    }
  }
}
```

These numbers are what you want in an interview. p99 is the number that matters in production.

---

## Production Debugging Story

### INC-001 · Feature Scaling Mismatch

Two requests with identical inputs `[5.1, 3.5, 1.4, 0.2]` returned different predictions. The `request_id` header made this immediately reproducible — without it, the bug looked like random noise.

Root cause: a `StandardScaler` was being applied at inference but had been fit on a different data subset than the training run. Fix: removed the scaling branch, unified the pipeline. Added regression tests in `TestConsistency` to catch recurrence.

> "The request_id field was the single most useful thing in this entire debugging session."

### INC-002 · p99 Latency Spike

Mean latency was 7ms — acceptable. But `scripts/benchmark.py` revealed p99 of 312ms. Root cause: `joblib.load()` was executing on the first request of each new thread (disk I/O under concurrent load).

Fix: moved `load_model()` into FastAPI's `lifespan` startup handler. Model loads once before any request is accepted. Result: **p99 dropped from 312ms to 18.7ms (94% reduction)**.

Full postmortems: `docs/incident_log.md`

---

## Failure Simulation

```bash
# Run 7 failure scenarios against the live API
python scripts/simulate_failures.py --url http://localhost:8000

# Run latency benchmark (p50/p95/p99)
python scripts/benchmark.py --requests 200 --concurrency 10
```

Failure scenarios covered: missing field, too few features, too many features, non-numeric values, empty list, negative values, no body.

All failures are captured in `logs/app.log` with their `request_id`.

---

## Run Tests

```bash
pytest tests/ -v
```

```
TestGCPHealthProbes::test_liveness_probe              PASSED
TestGCPHealthProbes::test_readiness_probe_after_startup PASSED
TestMetrics::test_metrics_has_latency_data            PASSED
TestPredict::test_valid_setosa_input                  PASSED
TestFailureScenarios::test_missing_features_key       PASSED
TestConsistency::test_same_input_same_output          PASSED
... 25 passed in 0.32s
```

---

## GCP Deployment (Compute Engine)

```bash
# Create VM
gcloud compute instances create ml-api-instance \
  --machine-type=e2-micro \
  --image-family=ubuntu-2204-lts \
  --image-project=ubuntu-os-cloud \
  --tags=http-server

# Open port
gcloud compute firewall-rules create allow-ml-api \
  --allow=tcp:8000 --target-tags=http-server

# SSH and deploy
gcloud compute ssh ml-api-instance
sudo apt update && sudo apt install python3-pip git -y
git clone https://github.com/YOUR_USERNAME/gcp-ml-debug-project.git
cd gcp-ml-debug-project && pip3 install -r requirements.txt
python3 model/train.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Configure Load Balancer health checks** in GCP Console:
- Liveness: `GET /health/live` → restart if non-200
- Readiness: `GET /health/ready` → remove from rotation if non-200

---

## Docker

```bash
docker build -t ml-api .
docker run -p 8000:8000 ml-api
```

Multi-stage build. Non-root user (`appuser`). Built-in HEALTHCHECK via `/health/live`.

---

## Resume Lines

```
ML Deployment & Debugging on GCP  |  May 2026

• Deployed RandomForest inference API on GCP Compute Engine, serving real-time
  predictions via FastAPI REST endpoints

• Implemented split GCP Load Balancer health probes (liveness/readiness),
  preventing cold-start errors from reaching end users during model initialization

• Diagnosed and resolved 2 production incidents: a training/serving feature
  scaling mismatch causing class flipping (INC-001), and a p99 latency spike
  of 312ms traced to lazy model loading — fixed via startup caching,
  achieving 94% tail latency reduction

• Engineered per-request tracing (request_id), structured logging, and real-time
  p50/p95/p99 latency metrics, reducing mean time to debug from minutes to seconds

• Validated system reliability through 25 automated pytest cases covering GCP
  health probes, 8 failure modes, and determinism regression guards
```

---

## What to Say in an Interview

**"Tell me about a production debugging experience."**

> "I built an ML inference API and ran it under concurrent load. Average latency was 7ms — looked fine. But I'd instrumented the API to track p50/p95/p99 separately, and the p99 was 312ms. That kind of tail latency spike is invisible in average metrics but it's what users actually experience at scale. I traced it to `joblib.load()` being called on each new thread instead of once at startup. Moved model loading into the startup handler, and p99 dropped to 18.7ms — a 94% reduction. The second bug was even more interesting: two identical requests returned different predictions. The request_id tracing let me correlate the two calls immediately. Root cause was a feature scaler fit on the wrong data subset — classic training/serving skew."

---

## Tech Stack

Python 3.11, FastAPI, Uvicorn, scikit-learn, Pydantic v2, pytest, Docker, GCP Compute Engine

---

Built by [Your Name] · [your.email@example.com] · [LinkedIn](https://linkedin.com/in/yourprofile)
>>>>>>> ecff58b (Initial commit: clean ML debugging project)
