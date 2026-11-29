"""Document loading, cleaning, chunking and indexing into a Chroma collection."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb

from .embeddings import Embedder


@dataclass
class Page:
    source: str
    page: int
    text: str


def clean_text(text: str) -> str:
    """Normalise PDF text: re-join words hyphenated across line breaks, collapse whitespace."""
    text = re.sub(r"-\n(?=[a-zäöüß])", "", text)  # "Aus-\nbildung" -> "Ausbildung"
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_documents(docs_dir: Path) -> tuple[list[Page], list[str]]:
    """Return (pages, warnings). Supports .pdf, .txt and .md."""
    from pypdf import PdfReader

    pages: list[Page] = []
    warnings: list[str] = []
    for path in sorted(Path(docs_dir).rglob("*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            empty = 0
            for i, p in enumerate(reader.pages, start=1):
                text = clean_text(p.extract_text() or "")
                if text:
                    pages.append(Page(path.name, i, text))
                else:
                    empty += 1
            if empty:
                warnings.append(f"{path.name}: {empty} page(s) without extractable text (scanned? needs OCR)")
        elif suffix in {".txt", ".md"}:
            text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
            if text:
                pages.append(Page(path.name, 1, text))
    return pages, warnings


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Sliding window over whitespace-separated words."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_")


def collection_name(chunk_size: int, overlap: int, embedder_name: str) -> str:
    return f"docs_w{chunk_size}_o{overlap}_{_slug(embedder_name)}"[:100]


def build_index(
    docs_dir: Path,
    persist_dir: Path,
    embedder: Embedder,
    chunk_size: int = 200,
    overlap: int = 40,
    reset: bool = True,
) -> dict:
    """Chunk every page, embed the chunks and store them in a persistent Chroma collection.

    Chunks never cross page boundaries, so every citation has an exact page number.
    """
    pages, warnings = load_documents(Path(docs_dir))
    if not pages:
        raise SystemExit(f"No documents with text found in {docs_dir}")

    ids, texts, metas = [], [], []
    for pg in pages:
        for i, chunk in enumerate(chunk_words(pg.text, chunk_size, overlap)):
            if len(chunk) < 30:  # skip tiny fragments (page numbers, headers)
                continue
            cid = hashlib.sha1(f"{pg.source}|{pg.page}|{i}|{chunk[:60]}".encode()).hexdigest()
            ids.append(cid)
            texts.append(chunk)
            metas.append({"source": pg.source, "page": pg.page, "chunk": i})

    client = chromadb.PersistentClient(path=str(persist_dir))
    name = collection_name(chunk_size, overlap, embedder.name)
    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass
    col = client.get_or_create_collection(
        name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )
    embeddings = embedder.embed(texts)
    for i in range(0, len(ids), 256):
        sl = slice(i, i + 256)
        col.upsert(ids=ids[sl], documents=texts[sl], embeddings=embeddings[sl], metadatas=metas[sl])

    return {
        "collection": name,
        "documents": len({p.source for p in pages}),
        "pages": len(pages),
        "chunks": len(ids),
        "warnings": warnings,
    }
