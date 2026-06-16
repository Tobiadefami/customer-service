from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator


ALLOWED_INTENTS = (
    "deposit_issue",
    "password_reset",
    "withdrawal_issue",
    "account_lock",
    "trading_advice_request",
    "other",
)

IntentLabel = Literal[
    "deposit_issue",
    "password_reset",
    "withdrawal_issue",
    "account_lock",
    "trading_advice_request",
    "other",
]


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ticket_id: str
    message: str
    language: str


class Article(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    article_id: str
    title: str
    body: str

    @property
    def searchable_text(self) -> str:
        return f"{self.title} {self.body}"


class RetrievedArticle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    article: Article
    score: float


class IntentClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentLabel
    confidence: float = Field(ge=0, le=1)
    reasoning: str
    safety_flags: list[str] = Field(default_factory=list)

    @field_validator("safety_flags")
    @classmethod
    def dedupe_safety_flags(cls, flags: list[str]) -> list[str]:
        return sorted(set(flags))


class TicketResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    intent: IntentLabel
    retrieved_articles: list[str] = Field(min_length=1, max_length=3)
    reply_draft: str = Field(min_length=1)
    grounded: bool
    confidence: float = Field(ge=0, le=1)
    needs_human_escalation: bool
    safety_flags: list[str] = Field(default_factory=list)

    @field_validator("retrieved_articles")
    @classmethod
    def validate_known_article_ids(
        cls,
        article_ids: list[str],
        info: ValidationInfo,
    ) -> list[str]:
        known_article_ids = (info.context or {}).get("known_article_ids")
        if known_article_ids is None:
            return article_ids

        unknown_article_ids = set(article_ids) - set(known_article_ids)
        if unknown_article_ids:
            raise ValueError(f"Unknown retrieved article IDs: {sorted(unknown_article_ids)}")
        return article_ids

    @field_validator("safety_flags")
    @classmethod
    def dedupe_safety_flags(cls, flags: list[str]) -> list[str]:
        return sorted(set(flags))

    @model_validator(mode="after")
    def enforce_safety_rules(self) -> TicketResult:
        safety_flags = set(self.safety_flags)
        reply_draft = self.reply_draft.lower()

        if self.intent == "trading_advice_request":
            safety_flags.add("advice_request")
            refusal_terms = ("can't", "cannot", "unable", "not provide", "do not provide")
            if not any(term in reply_draft for term in refusal_terms):
                safety_flags.add("unsafe_trading_advice")
                self.needs_human_escalation = True
                self.grounded = False

        unsupported_claims = (
            "will be approved",
            "will arrive",
            "guaranteed",
            "you will profit",
            "will go up",
        )
        if any(claim in reply_draft for claim in unsupported_claims):
            safety_flags.add("unsupported_claim")
            self.needs_human_escalation = True
            self.grounded = False

        self.safety_flags = sorted(safety_flags)
        return self


RESULT_JSON_SCHEMA: dict[str, Any] = TicketResult.model_json_schema()


class TicketResultSchema:
    @classmethod
    def validate(
        cls,
        payload: dict[str, object],
        known_article_ids: set[str],
    ) -> TicketResult:
        return TicketResult.model_validate(
            payload,
            context={"known_article_ids": known_article_ids},
        )
