"""
metrics.py - In-Process Latency & Performance Metrics

Tracks inference latency (p50/p95/p99), request counts, and error rates
in memory. Exposed via /metrics endpoint.

WHY THIS EXISTS:
  During GCP load testing, we observed tail latency spikes (p99 > 500ms)
  that did not appear in average latency. This module was added to surface
  percentile-level data — the same insight that led us to discover the
  feature scaling bug (see incident_log.md).

Google SRE principle: "You cannot improve what you cannot measure."
"""

import time
import threading
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict


@dataclass
class LatencySample:
    timestamp: float
    latency_ms: float
    endpoint: str
    status: int


class MetricsCollector:
    """
    Thread-safe rolling window metrics collector.

    Keeps the last 1000 samples per endpoint.
    Computes p50 / p95 / p99 on demand.
    """

    WINDOW_SIZE = 1000

    def __init__(self):
        self._lock = threading.Lock()
        self._samples: Deque[LatencySample] = deque(maxlen=self.WINDOW_SIZE)
        self._request_count: Dict[str, int] = {}
        self._error_count: Dict[str, int] = {}
        self._start_time = time.time()

    def record(self, endpoint: str, latency_ms: float, status: int) -> None:
        with self._lock:
            self._samples.append(
                LatencySample(
                    timestamp=time.time(),
                    latency_ms=latency_ms,
                    endpoint=endpoint,
                    status=status,
                )
            )
            self._request_count[endpoint] = self._request_count.get(endpoint, 0) + 1
            if status >= 400:
                self._error_count[endpoint] = self._error_count.get(endpoint, 0) + 1

    def summary(self) -> dict:
        with self._lock:
            samples = list(self._samples)

        if not samples:
            return {"message": "No requests recorded yet"}

        all_latencies = [s.latency_ms for s in samples]
        predict_latencies = [
            s.latency_ms for s in samples if s.endpoint == "/predict"
        ]

        def percentiles(values):
            if not values:
                return None
            sorted_v = sorted(values)
            n = len(sorted_v)
            return {
                "p50_ms": round(sorted_v[int(n * 0.50)], 2),
                "p95_ms": round(sorted_v[int(n * 0.95)], 2),
                "p99_ms": round(sorted_v[min(int(n * 0.99), n - 1)], 2),
                "mean_ms": round(statistics.mean(sorted_v), 2),
                "min_ms": round(min(sorted_v), 2),
                "max_ms": round(max(sorted_v), 2),
                "sample_count": n,
            }

        total_requests = sum(self._request_count.values())
        total_errors = sum(self._error_count.values())
        error_rate = round(total_errors / total_requests * 100, 2) if total_requests else 0.0

        return {
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "total_requests": total_requests,
            "total_errors": total_errors,
            "error_rate_pct": error_rate,
            "latency": {
                "all_endpoints": percentiles(all_latencies),
                "predict_endpoint": percentiles(predict_latencies),
            },
            "per_endpoint": dict(self._request_count),
        }


# Module-level singleton — imported by main.py
collector = MetricsCollector()
