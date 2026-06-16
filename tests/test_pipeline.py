from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pydantic import ValidationError

from customer_service_ai.config import AppConfig, load_app_config
from customer_service_ai.llm import support_llm
from customer_service_ai.llm.support_llm import MockSupportLLM, select_llm_client
from customer_service_ai.pipeline import CustomerSupportPipeline
from customer_service_ai.rag.prompts import SYSTEM_INSTRUCTION
from customer_service_ai.validation.schemas import ALLOWED_INTENTS, TicketResult, TicketResultSchema


class LLMFirstPipelineTests(unittest.TestCase):
    def test_mock_llm_is_default_without_key(self) -> None:
        previous_key = os.environ.pop("OPENAI_API_KEY", None)
        previous_mode = os.environ.pop("SERVICE_MODEL_MODE", None)
        try:
            client = select_llm_client()
        finally:
            if previous_key is not None:
                os.environ["OPENAI_API_KEY"] = previous_key
            if previous_mode is not None:
                os.environ["SERVICE_MODEL_MODE"] = previous_mode

        self.assertIsInstance(client, MockSupportLLM)

    def test_default_mode_stays_mock_even_when_key_exists(self) -> None:
        previous_key = os.environ.get("OPENAI_API_KEY")
        previous_mode = os.environ.pop("SERVICE_MODEL_MODE", None)
        os.environ["OPENAI_API_KEY"] = "sk-test"
        try:
            with patch.object(support_llm, "OpenAISupportLLM", return_value=object()):
                client = select_llm_client()
        finally:
            if previous_key is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = previous_key
            if previous_mode is not None:
                os.environ["SERVICE_MODEL_MODE"] = previous_mode

        self.assertIsInstance(client, MockSupportLLM)

    def test_app_config_reads_openai_key_from_root_dotenv(self) -> None:
        with TemporaryDirectory() as temp_dir:
            app_root = Path(temp_dir)
            (app_root / ".env").write_text(
                "OPENAI_API_KEY=sk-from-dotenv\nOPENAI_MODEL=gpt-test\n",
                encoding="utf-8",
            )

            config = load_app_config(app_root)

        self.assertEqual(config.openai_api_key, "sk-from-dotenv")
        self.assertEqual(config.openai_model, "gpt-test")

    def test_select_llm_ignores_system_openai_key_without_dotenv_key(self) -> None:
        previous_key = os.environ.get("OPENAI_API_KEY")
        previous_mode = os.environ.get("SERVICE_MODEL_MODE")
        os.environ["OPENAI_API_KEY"] = "sk-system-only"
        os.environ["SERVICE_MODEL_MODE"] = "auto"
        try:
            with patch.object(support_llm, "load_app_config", return_value=AppConfig()):
                with patch.object(support_llm, "OpenAISupportLLM", return_value=object()):
                    client = select_llm_client()
        finally:
            if previous_key is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = previous_key
            if previous_mode is None:
                os.environ.pop("SERVICE_MODEL_MODE", None)
            else:
                os.environ["SERVICE_MODEL_MODE"] = previous_mode

        self.assertIsInstance(client, MockSupportLLM)

    def test_schema_rejects_invalid_intent(self) -> None:
        payload = {
            "ticket_id": "T99",
            "intent": "billing",
            "retrieved_articles": ["A1"],
            "reply_draft": "A grounded response.",
            "grounded": True,
            "confidence": 0.8,
            "needs_human_escalation": False,
            "safety_flags": [],
        }

        with self.assertRaises(ValidationError):
            TicketResultSchema.validate(payload, known_article_ids={"A1"})

    def test_result_schema_is_pydantic_model(self) -> None:
        result = TicketResultSchema.validate(
            {
                "ticket_id": "T99",
                "intent": "deposit_issue",
                "retrieved_articles": ["A1"],
                "reply_draft": "A grounded response.",
                "grounded": True,
                "confidence": 0.8,
                "needs_human_escalation": False,
                "safety_flags": [],
            },
            known_article_ids={"A1"},
        )

        schema = TicketResult.model_json_schema()

        self.assertIsInstance(result, TicketResult)
        self.assertEqual(schema["properties"]["intent"]["enum"], list(ALLOWED_INTENTS))

    def test_package_layout_exposes_responsibilities(self) -> None:
        self.assertEqual(CustomerSupportPipeline.__module__, "customer_service_ai.pipeline")
        self.assertEqual(MockSupportLLM.__module__, "customer_service_ai.llm.support_llm")
        self.assertEqual(TicketResult.__module__, "customer_service_ai.validation.schemas")

    def test_pipeline_uses_structured_mock_generation(self) -> None:
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            pipeline = CustomerSupportPipeline(
                llm_client=MockSupportLLM(),
                results_path=output_dir / "results.json",
                debug_path=output_dir / "debug_report.json",
            )
            pipeline.run()

            debug_report = (output_dir / "debug_report.json").read_text(encoding="utf-8")

        self.assertIn("mock", debug_report)
        self.assertIn("structured", debug_report)
        self.assertIn("Do not invent account-specific facts", SYSTEM_INSTRUCTION)
        self.assertIn("trading_advice_request", ALLOWED_INTENTS)


if __name__ == "__main__":
    unittest.main()
