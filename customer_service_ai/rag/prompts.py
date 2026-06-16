from __future__ import annotations

from customer_service_ai.validation.schemas import ALLOWED_INTENTS


SYSTEM_INSTRUCTION = """You are a customer support AI for a digital platform.
Use only the retrieved help-center snippets supplied in the prompt.
Do not invent account-specific facts.
Do not promise payment, deposit, withdrawal, verification, or trading outcomes.
Do not provide investment advice, market predictions, profit guarantees, or asset recommendations.
If the retrieved context is insufficient, say so, lower confidence, and set a safety flag or escalation.
Return only data that matches the requested structured schema."""

CLASSIFIER_INSTRUCTION = f"""Classify the support ticket into exactly one intent.
Allowed intents: {", ".join(ALLOWED_INTENTS)}.
Return a structured object with intent, confidence, reasoning, and safety_flags."""

REPLY_INSTRUCTION = """Draft a grounded support reply using the ticket, predicted intent, and retrieved snippets.
The reply must answer directly, cite no unavailable facts, and stay within the retrieved article content.
Return the final required ticket output schema."""


def build_classifier_prompt(ticket_id: str, message: str) -> str:
    return f"""Ticket ID: {ticket_id}
Message: {message}"""


def build_reply_prompt(
    ticket_id: str,
    message: str,
    intent: str,
    retrieved_snippets: list[dict[str, object]],
) -> str:
    return f"""Ticket ID: {ticket_id}
Message: {message}
Predicted intent: {intent}
Retrieved snippets:
{retrieved_snippets}"""
