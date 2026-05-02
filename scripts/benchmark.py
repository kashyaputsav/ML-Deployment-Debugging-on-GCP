"""
benchmark.py - Latency Benchmarking Script

Sends N concurrent requests to the /predict endpoint and reports
p50 / p95 / p99 latency. This is how INC-002 was discovered.

Usage:
    python scripts/benchmark.py                        # defaults
    python scripts/benchmark.py --url http://EXTERNAL_IP:8000
    python scripts/benchmark.py --requests 500 --concurrency 20

Output (example):
    ┌─────────────────────────────────────────┐
    │       Latency Benchmark Results         │
    ├──────────────┬──────────────────────────┤
    │ p50          │  6.1ms                   │
    │ p95          │ 12.4ms                   │
    │ p99          │ 18.7ms                   │
    │ mean         │  7.2ms                   │
    │ error rate   │  0.0%                    │
    └──────────────┴──────────────────────────┘
"""

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import requests
except ImportError:
    print("Install requests: pip install requests")
    sys.exit(1)

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

SAMPLE_PAYLOAD = {"features": [5.1, 3.5, 1.4, 0.2]}


def single_request(url: str, session: requests.Session) -> dict:
    start = time.perf_counter()
    try:
        r = session.post(url, json=SAMPLE_PAYLOAD, timeout=10)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {"latency_ms": elapsed_ms, "status": r.status_code, "error": None}
    except Exception as e:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {"latency_ms": elapsed_ms, "status": 0, "error": str(e)}


def run_benchmark(base_url: str, n_requests: int, concurrency: int):
    predict_url = f"{base_url}/predict"

    print(f"\n{BOLD}{CYAN}=== ML API Latency Benchmark ==={RESET}")
    print(f"  URL:         {predict_url}")
    print(f"  Requests:    {n_requests}")
    print(f"  Concurrency: {concurrency}")
    print(f"  Payload:     {SAMPLE_PAYLOAD}\n")

    # Warm up
    print("  Warming up (3 requests)...")
    with requests.Session() as s:
        for _ in range(3):
            single_request(predict_url, s)

    # Actual benchmark
    print(f"  Running {n_requests} requests...\n")
    results = []
    errors = 0

    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(single_request, predict_url, session)
                for _ in range(n_requests)
            ]
            for i, future in enumerate(as_completed(futures), 1):
                r = future.result()
                results.append(r)
                if r["error"] or r["status"] >= 400:
                    errors += 1
                if i % 50 == 0 or i == n_requests:
                    pct = int(i / n_requests * 40)
                    bar = "█" * pct + "░" * (40 - pct)
                    print(f"\r  [{bar}] {i}/{n_requests}", end="", flush=True)

    print("\n")

    latencies = sorted(r["latency_ms"] for r in results)
    n = len(latencies)

    def pct(p):
        return round(latencies[min(int(n * p / 100), n - 1)], 1)

    p50 = pct(50)
    p95 = pct(95)
    p99 = pct(99)
    mean = round(statistics.mean(latencies), 1)
    min_l = round(min(latencies), 1)
    max_l = round(max(latencies), 1)
    error_rate = round(errors / n * 100, 1)

    def color_latency(val, warn=50, bad=100):
        if val < warn:
            return f"{GREEN}{val}ms{RESET}"
        elif val < bad:
            return f"{YELLOW}{val}ms{RESET}"
        else:
            return f"{RED}{val}ms{RESET}"

    print(f"  {BOLD}Results ({n} samples){RESET}")
    print(f"  {'─' * 35}")
    print(f"  {'p50 (median):':<20} {color_latency(p50)}")
    print(f"  {'p95:':<20} {color_latency(p95, warn=100, bad=200)}")
    print(f"  {'p99:':<20} {color_latency(p99, warn=200, bad=400)}")
    print(f"  {'mean:':<20} {mean}ms")
    print(f"  {'min:':<20} {min_l}ms")
    print(f"  {'max:':<20} {max_l}ms")
    print(f"  {'─' * 35}")

    err_str = f"{RED}{error_rate}%{RESET}" if error_rate > 0 else f"{GREEN}{error_rate}%{RESET}"
    print(f"  {'error rate:':<20} {err_str}  ({errors}/{n} failed)")
    print()

    # SLO summary
    slo_p99 = 200  # ms
    slo_error = 1.0  # %
    slo_pass = p99 <= slo_p99 and error_rate <= slo_error

    icon = f"{GREEN}✅ PASS{RESET}" if slo_pass else f"{RED}❌ FAIL{RESET}"
    print(f"  {BOLD}SLO Check{RESET} (p99 ≤ {slo_p99}ms, error_rate ≤ {slo_error}%): {icon}")
    print()

    return {"p50": p50, "p95": p95, "p99": p99, "mean": mean, "error_rate": error_rate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark the ML inference API")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()

    run_benchmark(args.url, args.requests, args.concurrency)
