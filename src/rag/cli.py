"""Command line interface: build an index and ask questions.

    python -m rag.cli ingest --docs data/pdfs --chunk-words 200
    python -m rag.cli ask "Wie lange dauert die Regelstudienzeit?" -k 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import get_settings
from .embeddings import make_embedder
from .generate import answer
from .ingest import build_index, collection_name
from .retrieve import get_collection, retrieve


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    p = argparse.ArgumentParser(prog="rag")
    p.add_argument("--embedder", default="openai", choices=["openai", "hash"])
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="chunk, embed and index documents")
    ing.add_argument("--docs", type=Path, default=s.docs_dir)
    ing.add_argument("--chunk-words", type=int, default=s.chunk_words)
    ing.add_argument("--overlap", type=int, default=s.overlap_words)

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=s.top_k)
    ask.add_argument("--chunk-words", type=int, default=s.chunk_words)
    ask.add_argument("--overlap", type=int, default=s.overlap_words)

    args = p.parse_args(argv)
    embedder = make_embedder(args.embedder)

    if args.cmd == "ingest":
        stats = build_index(args.docs, s.persist_dir, embedder, args.chunk_words, args.overlap)
        print(f"Indexed {stats['chunks']} chunks from {stats['documents']} documents "
              f"({stats['pages']} pages) into '{stats['collection']}'")
        for w in stats["warnings"]:
            print("WARNING:", w)
        return

    col = get_collection(s.persist_dir, collection_name(args.chunk_words, args.overlap, embedder.name))
    hits = retrieve(args.question, embedder, col, args.k)
    ans = answer(args.question, hits)
    print("\n" + (ans.text or "Not found in the documents.") + "\n")
    print("Sources:")
    for h in (ans.cited or hits):
        print(f"  [{h.rank}] {h.source}, p. {h.page} (similarity {h.score:.2f})")


if __name__ == "__main__":
    main()
