from __future__ import annotations

from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict

from customer_service_ai.io import BASE_DIR


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"


def load_app_config(app_root: Path = BASE_DIR) -> AppConfig:
    env_path = app_root / ".env"
    if not env_path.exists():
        return AppConfig()

    env_values = dotenv_values(env_path)
    openai_api_key = env_values.get("OPENAI_API_KEY") or None
    openai_model = env_values.get("OPENAI_MODEL") or "gpt-4.1-mini"
    return AppConfig(openai_api_key=openai_api_key, openai_model=openai_model)
