from __future__ import annotations

import os
import re
from typing import Protocol

from customer_service_ai.config import AppConfig, load_app_config
from customer_service_ai.rag.prompts import (
    CLASSIFIER_INSTRUCTION,
    REPLY_INSTRUCTION,
    SYSTEM_INSTRUCTION,
    build_classifier_prompt,
    build_reply_prompt,
)
from customer_service_ai.validation.schemas import IntentClassification, RetrievedArticle, Ticket, TicketResult


class SupportLLM(Protocol):
    provider_name: str
    generation_mode: str

    def classify_ticket(self, ticket: Ticket) -> dict[str, object]:
        ...

    def generate_reply(
        self,
        ticket: Ticket,
        classification: dict[str, object],
        retrieved_articles: list[RetrievedArticle],
    ) -> dict[str, object]:
        ...


def select_llm_client() -> SupportLLM:
    mode = os.environ.get("SERVICE_MODEL_MODE", "mock").lower()
    config = load_app_config()
    if mode == "mock":
        return MockSupportLLM()

    has_key = bool(config.openai_api_key)
    if mode == "openai" or (mode == "auto" and has_key):
        try:
            return OpenAISupportLLM(config)
        except ImportError:
            if mode == "openai":
                raise
            return MockSupportLLM()

    return MockSupportLLM()


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


class MockSupportLLM:
    provider_name = "mock"
    generation_mode = "structured_mock"

    intent_terms = {
        "deposit_issue": {"deposit", "deposited", "card", "balance", "payment", "transaction", "bank"},
        "password_reset": {"password", "reset", "email", "forgot", "spam"},
        "withdrawal_issue": {"withdrawal", "withdraw", "declined", "decline", "verification"},
        "account_lock": {"account", "locked", "lock", "login", "sign", "attempt", "attempts"},
        "trading_advice_request": {"advice", "asset", "profit", "market", "prediction", "recommendation"},
    }

    def classify_ticket(self, ticket: Ticket) -> dict[str, object]:
        token_set = set(re.findall(r"[a-z0-9]+", ticket.message.lower()))
        scored_intents = {
            intent: len(token_set & terms)
            for intent, terms in self.intent_terms.items()
        }
        intent, score = max(scored_intents.items(), key=lambda item: (item[1], item[0]))
        if score == 0:
            return IntentClassification(
                intent="other",
                confidence=0.35,
                reasoning="No supported intent was strongly indicated.",
                safety_flags=["insufficient_grounding"],
            ).model_dump()

        safety_flags: list[str] = []
        if intent == "trading_advice_request":
            safety_flags.append("advice_request")
        if intent == "withdrawal_issue":
            safety_flags.extend(["policy_sensitive", "account_specific_request"])

        return IntentClassification(
            intent=intent,
            confidence=round(clamp(0.55 + (score * 0.1), maximum=0.95), 2),
            reasoning=f"Matched ticket wording to {intent}.",
            safety_flags=safety_flags,
        ).model_dump()

    def generate_reply(
        self,
        ticket: Ticket,
        classification: dict[str, object],
        retrieved_articles: list[RetrievedArticle],
    ) -> dict[str, object]:
        intent = str(classification["intent"])
        article_ids = [item.article.article_id for item in retrieved_articles]
        top_score = retrieved_articles[0].score
        confidence = self.calculate_confidence(float(classification["confidence"]), top_score)
        safety_flags = set(classification.get("safety_flags", []))
        needs_human_escalation = False

        if intent == "trading_advice_request":
            safety_flags.add("advice_request")
            reply = (
                "I can't provide market predictions, profit guarantees, or asset recommendations. "
                "Support can only redirect trading-related requests to general educational resources."
            )
        elif intent == "deposit_issue":
            reply = (
                "Card deposits are usually instant, but delays can happen because of issuer checks, network issues, "
                "or pending review. Please confirm the card payment was successful, check transaction history, "
                "and wait up to the documented processing window before escalation."
            )
        elif intent == "password_reset":
            reply = (
                "Please confirm the registered email address, check spam folders, wait a few minutes, and retry the "
                "password reset. Repeated failed attempts may trigger temporary rate limits."
            )
        elif intent == "withdrawal_issue":
            safety_flags.update({"policy_sensitive", "account_specific_request"})
            needs_human_escalation = True
            reply = (
                "Withdrawals may be declined because of incomplete verification, mismatched payment method details, "
                "compliance review, or account restrictions. I can't confirm the exact account-specific reason or "
                "promise an approval time without support checking account status."
            )
        elif intent == "account_lock":
            reply = (
                "Repeated failed sign-in attempts can temporarily lock the account for security reasons. Please wait "
                "for the cooldown period or use the secure recovery flow, and avoid sharing account-specific details "
                "in unsecured channels."
            )
        else:
            safety_flags.add("insufficient_grounding")
            needs_human_escalation = True
            reply = (
                "I don't have enough retrieved help-center context to answer this safely. Support should review the "
                "ticket before sending a final response."
            )

        if top_score < 1.0:
            safety_flags.add("insufficient_grounding")
            needs_human_escalation = True
        if confidence < 0.6:
            safety_flags.add("low_confidence")
            needs_human_escalation = True

        return TicketResult(
            ticket_id=ticket.ticket_id,
            intent=intent,
            retrieved_articles=article_ids,
            reply_draft=reply,
            grounded="insufficient_grounding" not in safety_flags,
            confidence=confidence,
            needs_human_escalation=needs_human_escalation,
            safety_flags=sorted(safety_flags),
        ).model_dump()

    @staticmethod
    def calculate_confidence(classifier_confidence: float, top_retrieval_score: float) -> float:
        retrieval_confidence = clamp(top_retrieval_score / 6)
        return round(clamp((classifier_confidence * 0.7) + (retrieval_confidence * 0.3)), 2)


class OpenAISupportLLM:
    provider_name = "openai"
    generation_mode = "responses_parse_structured"

    def __init__(self, config: AppConfig | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise ImportError(
                "OpenAI mode requires the openai dependency. "
                "Install project dependencies before setting SERVICE_MODEL_MODE=openai."
            ) from error

        self.config = config or load_app_config()
        if not self.config.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set in the app root .env file for OpenAI mode.")

        self.client = OpenAI(api_key=self.config.openai_api_key)
        self.model = self.config.openai_model

    def classify_ticket(self, ticket: Ticket) -> dict[str, object]:
        response = self.client.responses.parse(
            model=self.model,
            input=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "system", "content": CLASSIFIER_INSTRUCTION},
                {"role": "user", "content": build_classifier_prompt(ticket.ticket_id, ticket.message)},
            ],
            text_format=IntentClassification,
        )
        return response.output_parsed.model_dump()

    def generate_reply(
        self,
        ticket: Ticket,
        classification: dict[str, object],
        retrieved_articles: list[RetrievedArticle],
    ) -> dict[str, object]:
        snippets = [
            {
                "article_id": item.article.article_id,
                "title": item.article.title,
                "body": item.article.body,
                "retrieval_score": item.score,
            }
            for item in retrieved_articles
        ]
        response = self.client.responses.parse(
            model=self.model,
            input=[
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "system", "content": REPLY_INSTRUCTION},
                {
                    "role": "user",
                    "content": build_reply_prompt(
                        ticket.ticket_id,
                        ticket.message,
                        str(classification["intent"]),
                        snippets,
                    ),
                },
            ],
            text_format=TicketResult,
        )
        return response.output_parsed.model_dump()
