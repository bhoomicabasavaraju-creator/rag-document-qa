"""Central settings. Everything can be overridden via environment variables or .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    embed_model: str = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    persist_dir: Path = ROOT / "chroma_db"
    docs_dir: Path = ROOT / "data" / "pdfs"
    chunk_words: int = 200
    overlap_words: int = 40
    top_k: int = 5


def get_settings() -> Settings:
    return Settings()
