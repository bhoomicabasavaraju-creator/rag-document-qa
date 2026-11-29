"""Vector retrieval over a Chroma collection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb

from .embeddings import Embedder


@dataclass
class Hit:
    rank: int
    text: str
    source: str
    page: int
    score: float  # cosine similarity, higher is better


def get_collection(persist_dir: Path, name: str):
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_collection(name, embedding_function=None)


def list_collection_names(persist_dir: Path) -> list[str]:
    client = chromadb.PersistentClient(path=str(persist_dir))
    return sorted(c if isinstance(c, str) else c.name for c in client.list_collections())


def _to_hits(res: dict) -> list[Hit]:
    hits = []
    for rank, (doc, meta, dist) in enumerate(
        zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1
    ):
        hits.append(Hit(rank, doc, meta["source"], int(meta["page"]), 1.0 - float(dist)))
    return hits


def retrieve(query: str, embedder: Embedder, collection, k: int = 5) -> list[Hit]:
    return retrieve_many([query], embedder, collection, k)[0]


def retrieve_many(queries: list[str], embedder: Embedder, collection, k: int = 5) -> list[list[Hit]]:
    """Embed all queries in one call, then search."""
    vectors = embedder.embed(queries)
    out = []
    for vec in vectors:
        res = collection.query(
            query_embeddings=[vec], n_results=k, include=["documents", "metadatas", "distances"]
        )
        out.append(_to_hits(res))
    return out
