from __future__ import annotations

from pathlib import Path

from customer_service_ai.io import BASE_DIR, read_json, write_json
from customer_service_ai.llm.support_llm import SupportLLM, select_llm_client
from customer_service_ai.rag.retrieval import BM25Retriever
from customer_service_ai.validation.schemas import Article, RetrievedArticle, Ticket, TicketResult, TicketResultSchema


class CustomerSupportPipeline:
    def __init__(
        self,
        tickets_path: Path = BASE_DIR / "tickets.json",
        articles_path: Path = BASE_DIR / "kb_articles.json",
        results_path: Path = BASE_DIR / "results.json",
        debug_path: Path = BASE_DIR / "debug_report.json",
        llm_client: SupportLLM | None = None,
    ) -> None:
        self.tickets_path = tickets_path
        self.articles_path = articles_path
        self.results_path = results_path
        self.debug_path = debug_path
        self.llm_client = llm_client or select_llm_client()

    def run(self) -> None:
        tickets, articles = self.load_data()
        retriever = self.index_kb(articles)
        known_article_ids = {article.article_id for article in articles}

        results: list[dict[str, object]] = []
        debug_entries: list[dict[str, object]] = []

        for ticket in tickets:
            classification = self.classify_intent(ticket)
            retrieved_articles = self.retrieve_context(retriever, ticket)
            draft = self.generate_reply(ticket, classification, retrieved_articles)
            result = self.validate_output(draft, known_article_ids)
            results.append(result.model_dump())
            debug_entries.append(
                self.build_debug_entry(ticket, classification, retrieved_articles, result)
            )

        self.write_results(results, debug_entries)

    def load_data(self) -> tuple[list[Ticket], list[Article]]:
        ticket_payload = read_json(self.tickets_path)
        article_payload = read_json(self.articles_path)
        if not isinstance(ticket_payload, list) or not isinstance(article_payload, list):
            raise ValueError("tickets.json and kb_articles.json must contain JSON arrays")

        tickets = [
            Ticket(
                ticket_id=str(item["id"]),
                message=str(item["message"]),
                language=str(item.get("language", "en")),
            )
            for item in ticket_payload
        ]
        articles = [
            Article(
                article_id=str(item["article_id"]),
                title=str(item["title"]),
                body=str(item["body"]),
            )
            for item in article_payload
        ]
        return tickets, articles

    def index_kb(self, articles: list[Article]) -> BM25Retriever:
        return BM25Retriever(articles)

    def classify_intent(self, ticket: Ticket) -> dict[str, object]:
        return self.llm_client.classify_ticket(ticket)

    def retrieve_context(self, retriever: BM25Retriever, ticket: Ticket) -> list[RetrievedArticle]:
        return retriever.retrieve(ticket.message)

    def generate_reply(
        self,
        ticket: Ticket,
        classification: dict[str, object],
        retrieved_articles: list[RetrievedArticle],
    ) -> dict[str, object]:
        return self.llm_client.generate_reply(ticket, classification, retrieved_articles)

    def validate_output(
        self,
        draft: dict[str, object],
        known_article_ids: set[str],
    ) -> TicketResult:
        return TicketResultSchema.validate(draft, known_article_ids)

    def build_debug_entry(
        self,
        ticket: Ticket,
        classification: dict[str, object],
        retrieved_articles: list[RetrievedArticle],
        result: TicketResult,
    ) -> dict[str, object]:
        return {
            "ticket_id": ticket.ticket_id,
            "model_provider": self.llm_client.provider_name,
            "generation_mode": self.llm_client.generation_mode,
            "predicted_intent": classification["intent"],
            "classifier_confidence": classification["confidence"],
            "classifier_reasoning": classification.get("reasoning", ""),
            "retrieved_articles": [
                {
                    "article_id": item.article.article_id,
                    "title": item.article.title,
                    "score": item.score,
                }
                for item in retrieved_articles
            ],
            "final_confidence": result.confidence,
            "needs_human_escalation": result.needs_human_escalation,
            "safety_flags": result.safety_flags,
            "escalation_explanation": self.explain_escalation(result),
        }

    @staticmethod
    def explain_escalation(result: TicketResult) -> str:
        if not result.needs_human_escalation:
            return "No escalation: structured response is grounded in retrieved context."
        flags = ", ".join(result.safety_flags) or "none"
        return f"Escalated because structured validation or model output set safety flags: {flags}."

    def write_results(
        self,
        results: list[dict[str, object]],
        debug_entries: list[dict[str, object]],
    ) -> None:
        write_json(self.results_path, results)
        write_json(self.debug_path, debug_entries)
