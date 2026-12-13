"""Seed the API with demo tickets.

Usage (against a deployed instance):

    $env:API_URL = "https://customer-support-ai.onrender.com"
    $env:API_KEY = "your-app-key"
    uv run python -m scripts.seed_demo_tickets

The script uses only the standard library, talks to the public API (so the
classifiers and vector upsert run exactly as they do for real clients), and is
idempotent: tickets whose text already exists are skipped.
"""

import json
import os
import urllib.error
import urllib.request

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
TIMEOUT_SECONDS = 120

DEMO_TICKETS = [
    "I have been waiting for my replacement card for two weeks",
    "Someone stole my card and I see transactions I don't recognize",
    "I lost my card yesterday and need a replacement",
    "I forgot my PIN and cannot access my card",
    "Why was I charged twice for the same transaction?",
    "There is a cash withdrawal I don't recognize",
    "I can't log into my account",
    "How long does an international transfer take?",
    "My transfer was declined",
    "I was charged a fee for withdrawing cash",
    "I want to know how to change my registered phone number",
    "Which countries can I use my card in?",
]


def request(method: str, path: str, payload: dict | None = None) -> object:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"}

    if API_KEY:
        headers["X-API-Key"] = API_KEY

    req = urllib.request.Request(
        f"{API_URL}{path}",
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise SystemExit(f"{method} {path} -> HTTP {exc.code}: {body}") from exc


def main() -> None:
    tickets = request("GET", "/tickets")
    existing = {ticket["text"] for ticket in tickets}

    created = 0

    for text in DEMO_TICKETS:
        if text in existing:
            print(f"skip   {text}")
            continue

        ticket = request("POST", "/tickets", {"text": text})
        created += 1
        print(f"create #{ticket['id']:<3} {text}")

    print(
        f"\nDone: {created} created, "
        f"{len(DEMO_TICKETS) - created} already present ({API_URL})."
    )


if __name__ == "__main__":
    main()
