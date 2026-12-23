"""Wait until the production Advisor reports the exact rebuilt index."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


DEFAULT_HEALTH_URL = (
    "https://us-central1-ai-discovery-platform.cloudfunctions.net/"
    "proxyAdvisorRequest"
)


def read_health(url):
    request = Request(
        url,
        data=json.dumps({"data": {"path": "/health"}}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=90) as response:
        envelope = json.load(response)
    return envelope.get("result") or envelope.get("data") or {}


def deployment_matches(health, expected, expected_claims):
    """Never settle the queue for a stale tool index or a lexical fallback."""
    live = health.get("index_manifest") or {}
    claims = health.get("claim_index") or {}
    claim_manifest = claims.get("manifest") or {}
    return (
        health.get("ok") is True
        and health.get("vectors_loaded") is True
        and health.get("items") == expected["rows"]
        and live.get("verified") is True
        and all(live.get(k) == v for k, v in expected.items())
        and claims.get("loaded") is True
        and claims.get("claims") == expected_claims["claims"]
        and claim_manifest.get("verified") is True
        and all(claim_manifest.get(k) == v for k, v in expected_claims.items())
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="index/index_manifest.json")
    parser.add_argument("--url", default=DEFAULT_HEALTH_URL)
    parser.add_argument("--health-file", help="Check a single authenticated Cloud Build response.")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--initial-delay", type=int, default=60)
    args = parser.parse_args()
    with open(args.manifest, encoding="utf-8") as handle:
        expected = json.load(handle)
    claim_path = Path(args.manifest).with_name("claims_manifest.json")
    with claim_path.open(encoding="utf-8") as handle:
        expected_claims = json.load(handle)
    expected_built_at = expected.get("built_at")
    expected_rows = expected.get("rows")
    if (
        not expected_built_at
        or not expected_rows
        or not expected_claims.get("built_at")
        or not expected_claims.get("claims")
        or expected_claims.get("tools") != expected_rows
    ):
        raise ValueError("Incomplete or inconsistent index manifests.")

    if args.health_file:
        with open(args.health_file, encoding="utf-8") as handle:
            health = json.load(handle)
        if not deployment_matches(health, expected, expected_claims):
            raise RuntimeError("Deployed tool or claim index is missing, unverified or stale.")
        print(f"Verified {expected_rows} tools and {expected_claims['claims']} claims.")
        return

    time.sleep(max(0, args.initial_delay))
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        try:
            last = read_health(args.url)
            if deployment_matches(last, expected, expected_claims):
                print(
                    "Production Advisor is serving index "
                    f"{expected_built_at} with {expected_rows} tools."
                )
                return
        except (OSError, ValueError):
            pass  # A deployment in progress may not yet return valid JSON.
        print("Waiting for production Advisor deployment...")
        time.sleep(30)
    raise TimeoutError("Production Advisor did not serve the rebuilt manifests in time.")


if __name__ == "__main__":
    main()
