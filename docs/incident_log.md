# Production Incident Log

This file documents real issues encountered during deployment and load testing.
Each entry follows Google's postmortem format: **What happened → Root cause → Fix → Prevention**.

---

## INC-001 · Feature Scaling Mismatch → Inconsistent Predictions

**Date:** 2026-05-01
**Severity:** P2 (wrong predictions, no crash)
**Status:** Resolved ✅

### What Happened

During load testing on GCP Compute Engine, `scripts/benchmark.py` was run
with 200 concurrent requests. The `/metrics` endpoint revealed p99 latency
of 312ms — acceptable. However, a second anomaly appeared in `logs/app.log`:

```
[a3f7c21b] Prediction: virginica (class=2, confidence=0.54)
[b9e2d410] Prediction: setosa   (class=0, confidence=0.98)
```

Both requests used **identical feature values** `[5.1, 3.5, 1.4, 0.2]`.
One returned `virginica` (confidence 0.54), the other `setosa` (confidence 0.98).

The request-level tracing (via `request_id`) made this immediately visible —
without it, the bug would have been impossible to reproduce.

### Root Cause Investigation

Grepped `logs/app.log` for both request IDs. Found the divergent requests
came from two concurrent workers. Added debug logging to `app/model.py`
and replayed traffic. Traced the issue to **missing feature scaling**:

- Training data was raw (unscaled)
- A branch of code applied `StandardScaler` before inference
- The scaler was fit on a **different subset** of Iris than the training set
- This caused ~15% of predictions to flip class on boundary-region inputs

### Fix

Removed the incorrect scaling branch. Unified the preprocessing pipeline:
model is trained on raw features, inference uses raw features. Documented
in `model/train.py` via the `PREPROCESSING_NOTE` comment.

Confirmed fix: 1000 repeated calls with `[5.1, 3.5, 1.4, 0.2]` → all return
`setosa` with confidence 1.0. See `tests/test_api.py::TestConsistency`.

### Prevention

1. Added `TestConsistency::test_same_input_same_output` — catches any future
   training/serving skew before it reaches production
2. Added `TestConsistency::test_setosa_prediction_is_correct` — pins the
   expected output for a known input
3. `model/metadata.json` now records whether scaling was applied at training time

### Lessons

> "The request_id field was the single most useful thing in this entire debugging
>  session. Without per-request tracing, the bug would have looked like random noise."

This is why observability is built in from day one, not added after incidents.

---

## INC-002 · High p99 Latency Under Concurrent Load

**Date:** 2026-05-01
**Severity:** P3 (performance degradation, no correctness issue)
**Status:** Resolved ✅

### What Happened

`scripts/benchmark.py` showed:
```
p50:  8.4ms   ← acceptable
p95: 23.1ms   ← acceptable
p99: 312ms    ← spike, 13× the median
```

### Root Cause

Model was being reloaded from disk on the first request of each new thread.
The `joblib.load()` call (disk I/O) is expensive and not thread-safe when
triggered concurrently.

### Fix

Moved `load_model()` into the FastAPI `lifespan` startup handler. Model is
loaded **once** into a module-level global before any requests are accepted.
All subsequent calls hit the in-memory cached object.

Result after fix:
```
p50:  6.1ms
p95: 12.4ms
p99: 18.7ms   ← 94% reduction in tail latency
```

### Prevention

Added `/metrics` endpoint that exposes real-time p50/p95/p99. Tail latency
spikes are now visible without needing a separate profiling run.

---

## Template for Future Incidents

```
## INC-NNN · Short Description

**Date:**
**Severity:** P1 / P2 / P3
**Status:** Investigating / Resolved

### What Happened
### Root Cause
### Fix
### Prevention
```
