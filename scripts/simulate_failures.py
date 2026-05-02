"""
simulate_failures.py - Production Failure Simulation Script
Run this against a live API to generate real error logs and demonstrate debugging.
Usage: python scripts/simulate_failures.py --url http://localhost:8000
"""

import argparse
import json
import sys
import time

try:
    import requests
except ImportError:
    print("Install requests: pip install requests")
    sys.exit(1)

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"
BOLD = "\033[1m"


def print_result(name, response, expected_status):
    status = response.status_code
    color = GREEN if status == expected_status else RED
    icon = "✅" if status == expected_status else "❌"
    print(f"  {icon} {name}")
    print(f"     Status: {color}{status}{RESET} (expected {expected_status})")
    try:
        body = response.json()
        print(f"     Response: {json.dumps(body, indent=None)[:120]}")
    except Exception:
        pass
    print()


def run_simulations(base_url: str):
    print(f"\n{BOLD}{BLUE}=== ML API Production Failure Simulation ==={RESET}")
    print(f"Target: {base_url}\n")

    # ── Health Check ────────────────────────────────────────────────────────
    print(f"{BOLD}[ Health Check ]{RESET}")
    r = requests.get(f"{base_url}/health")
    print_result("GET /health", r, 200)
    time.sleep(0.2)

    # ── Happy Path ──────────────────────────────────────────────────────────
    print(f"{BOLD}[ Happy Path ]{RESET}")
    r = requests.post(f"{base_url}/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    print_result("Valid Iris input (setosa)", r, 200)

    r = requests.post(f"{base_url}/predict", json={"features": [6.3, 2.8, 5.1, 1.5]})
    print_result("Valid Iris input (virginica)", r, 200)
    time.sleep(0.2)

    # ── Failure Scenarios ───────────────────────────────────────────────────
    print(f"{BOLD}[ Failure Scenarios — These Are Logged ]{RESET}")

    scenarios = [
        ("Missing 'features' key", {}, 400),
        ("Empty features list", {"features": []}, 400),
        ("Too few features (2 of 4)", {"features": [1.0, 2.0]}, 400),
        ("Too many features (5 of 4)", {"features": [1, 2, 3, 4, 5]}, 400),
        ("Non-numeric features (strings)", {"features": ["a", "b", "c", "d"]}, 422),
        ("Negative feature value", {"features": [-1.0, 3.5, 1.4, 0.2]}, 400),
        ("Features not a list (scalar)", {"features": 5.1}, 422),
    ]

    for name, payload, expected in scenarios:
        r = requests.post(f"{base_url}/predict", json=payload)
        print_result(name, r, expected)
        time.sleep(0.1)

    print(f"{BOLD}[ Model Info ]{RESET}")
    r = requests.get(f"{base_url}/model/info")
    print_result("GET /model/info", r, 200)

    print(f"{BOLD}{GREEN}Simulation complete! Check logs/app.log for captured errors.{RESET}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate production API failures")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    args = parser.parse_args()
    run_simulations(args.url)
