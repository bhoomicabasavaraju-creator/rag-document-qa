"""Embedding backends.

`OpenAIEmbedder` is the real one. `HashEmbedder` is a deterministic, offline bag-of-words
embedder used for tests and CI, so the whole pipeline can be exercised without an API key.
It is NOT meant to give good retrieval quality.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from typing import Protocol

from .config import get_settings


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, model: str | None = None, batch_size: int = 96, max_retries: int = 5):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model or get_settings().embed_model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.name = f"openai:{self.model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t.replace("\n", " ") for t in texts[i : i + self.batch_size]]
            out.extend(self._embed_batch(batch))
        return out

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        for attempt in range(self.max_retries):
            try:
                resp = self.client.embeddings.create(model=self.model, input=batch)
                return [d.embedding for d in resp.data]
            except Exception:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("unreachable")


class HashEmbedder:
    """Deterministic hashed bag-of-words vectors (L2-normalised). Offline, for tests only."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash:{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in re.findall(r"\w+", text.lower()):
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16) % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def make_embedder(kind: str = "openai") -> Embedder:
    if kind == "openai":
        return OpenAIEmbedder()
    if kind == "hash":
        return HashEmbedder()
    raise ValueError(f"unknown embedder: {kind}")
