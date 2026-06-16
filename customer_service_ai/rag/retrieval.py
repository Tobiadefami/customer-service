from __future__ import annotations

import math
import re
from collections import Counter

from customer_service_ai.validation.schemas import Article, RetrievedArticle


STOP_WORDS = {
    "a",
    "after",
    "ago",
    "am",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "can",
    "do",
    "for",
    "from",
    "go",
    "i",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "not",
    "now",
    "of",
    "or",
    "so",
    "the",
    "to",
    "too",
    "up",
    "was",
    "what",
    "which",
    "why",
    "will",
    "with",
    "you",
}


def normalize_token(token: str) -> str:
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ied"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [normalize_token(token) for token in raw_tokens if token not in STOP_WORDS]


class BM25Retriever:
    def __init__(self, articles: list[Article]) -> None:
        self.articles = articles
        self.document_tokens = [tokenize(article.searchable_text) for article in articles]
        self.document_lengths = [len(tokens) for tokens in self.document_tokens]
        self.average_document_length = sum(self.document_lengths) / max(len(self.document_lengths), 1)
        self.document_frequencies = self._document_frequencies(self.document_tokens)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedArticle]:
        query_terms = tokenize(query)
        scored_articles = [
            RetrievedArticle(article=article, score=self._score(query_terms, index))
            for index, article in enumerate(self.articles)
        ]
        ranked_articles = sorted(
            scored_articles,
            key=lambda item: (-item.score, item.article.article_id),
        )

        positive_articles = [item for item in ranked_articles if item.score > 0]
        if not positive_articles:
            return ranked_articles[:1]

        best_score = positive_articles[0].score
        selected = [
            item
            for item in positive_articles
            if item.score >= max(0.75, best_score * 0.3)
        ]
        return selected[:top_k]

    @staticmethod
    def _document_frequencies(document_tokens: list[list[str]]) -> Counter[str]:
        frequencies: Counter[str] = Counter()
        for tokens in document_tokens:
            frequencies.update(set(tokens))
        return frequencies

    def _score(self, query_terms: list[str], document_index: int) -> float:
        if not query_terms:
            return 0.0

        term_counts = Counter(self.document_tokens[document_index])
        document_length = self.document_lengths[document_index]
        score = 0.0
        total_documents = len(self.articles)
        k1 = 1.5
        b = 0.75

        for term in set(query_terms):
            term_frequency = term_counts[term]
            if term_frequency == 0:
                continue
            document_frequency = self.document_frequencies[term]
            inverse_document_frequency = math.log(
                1 + ((total_documents - document_frequency + 0.5) / (document_frequency + 0.5))
            )
            denominator = term_frequency + k1 * (
                1 - b + b * (document_length / self.average_document_length)
            )
            score += inverse_document_frequency * ((term_frequency * (k1 + 1)) / denominator)

        return round(score, 4)
