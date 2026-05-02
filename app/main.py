"""
main.py - FastAPI Application Entry Point

Production-grade ML inference API with:
  - Structured logging + per-request tracing (request_id)
  - GCP Load Balancer health probes (/health/live, /health/ready)
  - Real-time latency metrics (p50/p95/p99) via /metrics
  - Comprehensive input validation and error handling
  - Model caching (loaded once at startup, not per request)

INCIDENT HISTORY:
  INC-001 · Feature scaling mismatch -> inconsistent predictions (resolved)
  INC-002 · p99 latency spike from lazy model loading (resolved)
  See docs/incident_log.md for full postmortems.
"""

import time
import logging
import logging.config
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from app.schemas import PredictRequest, PredictResponse, HealthResponse, ErrorResponse
from app.model import load_model, predict, get_metadata
from app.utils import validate_input, generate_request_id
from app.metrics import collector as metrics

# ── Logging Setup ─────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)

LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "structured": {
            "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            "datefmt": "%Y-%m-%dT%H:%M:%S",
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "structured",
            "level": "INFO",
        },
        "file": {
            "class": "logging.FileHandler",
            "filename": "logs/app.log",
            "formatter": "structured",
            "level": "DEBUG",
        },
    },
    "root": {"level": "DEBUG", "handlers": ["console", "file"]},
}

logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger(__name__)

# ── App Lifecycle ──────────────────────────────────────────────────────────────
START_TIME = time.time()
APP_VERSION = "1.1.0"

# Readiness flag -- flips True after model is loaded.
# GCP Load Balancer checks /health/ready before sending traffic.
_model_ready = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: load model into memory before accepting traffic.
    This was the fix for INC-002 (p99 latency spikes from lazy loading).
    """
    global _model_ready
    logger.info("=== ML API Starting Up ===")
    load_model()
    _model_ready = True
    logger.info("Model loaded and cached. API ready to serve traffic.")
    yield
    logger.info("=== ML API Shutting Down ===")


# ── FastAPI App ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="GCP ML Inference API",
    description=(
        "Production ML inference API demonstrating cloud deployment, "
        "observability, and systematic debugging on GCP Compute Engine."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)


# ── Middleware: Request Logging + Metrics ─────────────────────────────────────
@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """
    Intercept every request to:
      1. Assign a unique request_id for end-to-end tracing
      2. Log entry/exit with method, path, status, and latency
      3. Record latency sample for p50/p95/p99 metrics

    This middleware was the primary tool used to diagnose INC-001:
    the request_id let us correlate two identical inputs to divergent outputs.
    """
    request_id = generate_request_id()
    request.state.request_id = request_id
    start = time.perf_counter()

    logger.info(f"[{request_id}] --> {request.method} {request.url.path}")

    response = await call_next(request)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(f"[{request_id}] <-- {response.status_code} | {elapsed_ms}ms")

    metrics.record(
        endpoint=request.url.path,
        latency_ms=elapsed_ms,
        status=response.status_code,
    )

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
    return response


# ── Exception Handlers ─────────────────────────────────────────────────────────
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.warning(f"[{request_id}] Validation error: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "detail": str(exc.errors()),
            "request_id": request_id,
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(f"[{request_id}] Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "detail": "An unexpected error occurred. Check logs for details.",
            "request_id": request_id,
        },
    )


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", summary="Root", tags=["Status"])
def root():
    return {"message": "GCP ML Inference API is running", "version": APP_VERSION}


# ── GCP Load Balancer Health Probes ───────────────────────────────────────────
# GCP uses TWO separate probe types:
#   /health/live  -> Liveness: is the process alive? (restart if fails)
#   /health/ready -> Readiness: is model loaded? (stop traffic if fails)
# Splitting these avoids routing traffic before the model is warm,
# and avoids restarts during cold start (both lessons from INC-002).

@app.get("/health/live", summary="Liveness Probe", tags=["Health"])
def health_live():
    """
    GCP Liveness Probe.
    Returns 200 as long as the process is running.
    GCP restarts the instance if this returns non-200.
    """
    return {"status": "alive", "version": APP_VERSION}


@app.get("/health/ready", summary="Readiness Probe", tags=["Health"])
def health_ready():
    """
    GCP Readiness Probe.
    Returns 200 only after the model is fully loaded.
    GCP Load Balancer stops sending traffic if this returns non-200.
    Prevents cold-start latency spikes from reaching end users (INC-002).
    """
    if not _model_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "reason": "Model still loading"},
        )
    uptime = round(time.time() - START_TIME, 2)
    return HealthResponse(
        status="ready",
        model_loaded=True,
        uptime_seconds=uptime,
        version=APP_VERSION,
    )


@app.get("/health", response_model=HealthResponse, summary="Health Check", tags=["Health"])
def health():
    """Combined health check for backwards compatibility."""
    uptime = round(time.time() - START_TIME, 2)
    return HealthResponse(
        status="healthy",
        model_loaded=_model_ready,
        uptime_seconds=uptime,
        version=APP_VERSION,
    )


# ── Metrics ───────────────────────────────────────────────────────────────────
@app.get("/metrics", summary="Latency Metrics (p50/p95/p99)", tags=["Observability"])
def get_metrics():
    """
    Real-time latency percentiles across all endpoints.
    Added after INC-002: average latency (7ms) masked a p99 spike of 312ms.
    After fixing model caching at startup, p99 dropped to 18.7ms (94% reduction).
    """
    return metrics.summary()


# ── Model Info ────────────────────────────────────────────────────────────────
@app.get("/model/info", summary="Model Metadata", tags=["Model"])
def model_info():
    """Return training metadata: accuracy, feature names, target classes."""
    return get_metadata()


# ── Predict ───────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse, summary="Run Inference", tags=["Model"])
def predict_endpoint(body: PredictRequest, request: Request):
    """
    Classify an Iris flower given 4 measurements.
    features: [sepal_length, sepal_width, petal_length, petal_width]

    PREPROCESSING NOTE: Features are passed raw (no scaling applied).
    Applying StandardScaler at inference without the same training fit
    caused INC-001 (class flipping on boundary samples).
    See docs/incident_log.md for full postmortem.
    """
    request_id = getattr(request.state, "request_id", generate_request_id())

    try:
        validate_input({"features": body.features})
        result = predict(body.features)

        logger.info(
            f"[{request_id}] Prediction: {result['label']} "
            f"(class={result['prediction']}, confidence={result['confidence']})"
        )

        return PredictResponse(
            prediction=result["prediction"],
            label=result["label"],
            confidence=result["confidence"],
            request_id=request_id,
        )

    except ValueError as e:
        logger.warning(f"[{request_id}] Invalid input: {e}")
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="Invalid Input",
                detail=str(e),
                request_id=request_id,
            ).model_dump(),
        )
    except Exception as e:
        logger.error(f"[{request_id}] Prediction failed: {e}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="Prediction Error",
                detail="Model inference failed. Check logs.",
                request_id=request_id,
            ).model_dump(),
        )
