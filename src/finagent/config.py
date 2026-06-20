"""Application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    db_path: Path = Path(os.getenv("FINAGENT_DB_PATH", ".finsight/memory.db"))
    risk_free_rate: float = float(os.getenv("FINAGENT_RISK_FREE_RATE", "0.045"))

    @property
    def llm_enabled(self) -> bool:
        return bool(self.openai_api_key)

