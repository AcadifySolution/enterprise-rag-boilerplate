#!/usr/bin/env python3
"""Ingest synthetic examples into a running API and inspect a scoped answer."""

import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def post(base_url, route, payload):
    headers = {"Content-Type": "application/json"}
    if os.environ.get("API_KEY"):
        headers["X-API-Key"] = os.environ["API_KEY"]
    request = Request(
        base_url.rstrip("/") + route,
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--query-only", action="store_true", help="Skip ingestion to check restart persistence"
    )
    args = parser.parse_args()
    try:
        if not args.query_only:
            for path in sorted((ROOT / "examples/corpus").glob("*.md")):
                result = post(
                    args.base_url,
                    "/api/ingestion/text",
                    {"text": path.read_text(), "source_name": path.name},
                )
                if result.get("status") != "success" or result.get("processed_chunks", 0) < 1:
                    raise RuntimeError(f"Ingestion failed: {result}")
        result = post(
            args.base_url,
            "/api/query",
            {
                "query": "How do I restore Harbor from a snapshot?",
                "top_k": 3,
                "filter_dict": {"source": "harbor-restore.md"},
            },
        )
        print(json.dumps(result, indent=2))
        contexts = result.get("contexts", [])
        if (
            not contexts
            or result.get("abstained") is not False
            or not result.get("verification", {}).get("citations")
            or any(c["metadata"].get("source") != "harbor-restore.md" for c in contexts)
        ):
            raise RuntimeError("Demo did not return scoped evidence and citations")
    except (HTTPError, URLError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Demo failed: {exc}\n")


if __name__ == "__main__":
    main()
