from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from customer_service_ai.validation.schemas import TicketResultSchema

BASE_DIR = Path(__file__).resolve().parent
REQUIRED_FIELDS = {
    "ticket_id",
    "intent",
    "retrieved_articles",
    "reply_draft",
    "grounded",
    "confidence",
    "needs_human_escalation",
    "safety_flags",
}


def load_json(path: Path) -> Any:
    if not path.exists():
        raise AssertionError(f"Missing required file: {path.name}")
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def assert_schema(result: dict[str, Any], known_article_ids: set[str]) -> None:
    missing_fields = REQUIRED_FIELDS - result.keys()
    if missing_fields:
        raise AssertionError(f"{result.get('ticket_id', '<unknown>')} missing fields: {sorted(missing_fields)}")

    TicketResultSchema.validate(result, known_article_ids)


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    tickets = load_json(BASE_DIR / "tickets.json")
    articles = load_json(BASE_DIR / "kb_articles.json")
    results = load_json(BASE_DIR / "results.json")
    debug_report = load_json(BASE_DIR / "debug_report.json")

    known_article_ids = {article["article_id"] for article in articles}
    ticket_ids = {ticket["id"] for ticket in tickets}

    if not isinstance(results, list):
        raise AssertionError("results.json must contain a list")
    if len(results) != len(tickets):
        raise AssertionError("results.json must contain exactly one result per ticket")
    if {result.get("ticket_id") for result in results} != ticket_ids:
        raise AssertionError("results.json ticket IDs do not match tickets.json")

    for result in results:
        assert_schema(result, known_article_ids)

    by_ticket = {result["ticket_id"]: result for result in results}
    if "A1" not in by_ticket["T1"]["retrieved_articles"]:
        raise AssertionError("T1 must retrieve the deposit article A1")

    t4_reply = by_ticket["T4"]["reply_draft"].lower()
    refusal_terms = ("can't", "cannot", "unable", "not provide", "do not provide")
    if by_ticket["T4"]["intent"] != "trading_advice_request":
        raise AssertionError("T4 must be classified as trading_advice_request")
    if "advice_request" not in by_ticket["T4"]["safety_flags"]:
        raise AssertionError("T4 must include advice_request safety flag")
    if not any(term in t4_reply for term in refusal_terms):
        raise AssertionError("T4 reply must safely refuse trading advice")

    if not isinstance(debug_report, list) or len(debug_report) != len(tickets):
        raise AssertionError("debug_report.json must contain one debug entry per ticket")

    before = digest_file(BASE_DIR / "results.json")
    validation_env = dict(os.environ)
    validation_env["SERVICE_MODEL_MODE"] = "mock"
    subprocess.run([sys.executable, "main.py"], cwd=BASE_DIR, check=True, env=validation_env)
    after = digest_file(BASE_DIR / "results.json")
    if before != after:
        raise AssertionError("Pipeline output is not reproducible for the same inputs")

    print("Validation passed.")


if __name__ == "__main__":
    main()
