"""Streamlit chat UI:  streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st  # noqa: E402

from rag.config import get_settings  # noqa: E402
from rag.embeddings import make_embedder  # noqa: E402
from rag.generate import answer  # noqa: E402
from rag.retrieve import get_collection, list_collection_names, retrieve  # noqa: E402

s = get_settings()
st.set_page_config(page_title="Document Q&A", page_icon="📄")
st.title("Document Q&A with sources")
st.caption("Answers come only from the indexed documents and cite their sources. If the documents do not "
           "contain the answer, the assistant says so.")

names = list_collection_names(s.persist_dir) if s.persist_dir.exists() else []
if not names:
    st.warning("No index found. Run: `python -m rag.cli ingest --docs data/pdfs`")
    st.stop()

with st.sidebar:
    collection_name = st.selectbox("Index (chunk size / embedder)", names)
    k = st.slider("Passages to retrieve (k)", 1, 10, s.top_k)
    st.caption("Retrieval-only mode shows what the search finds without calling the chat model.")
    retrieval_only = st.toggle("Retrieval only", value=False)

embedder = make_embedder("hash" if "hash" in collection_name else "openai")
question = st.chat_input("Ask a question about your documents")
if question:
    st.chat_message("user").write(question)
    hits = retrieve(question, embedder, get_collection(s.persist_dir, collection_name), k)
    with st.chat_message("assistant"):
        if retrieval_only:
            st.write("Top passages:")
        else:
            ans = answer(question, hits)
            st.write(ans.text or "I could not find this in the documents.")
        with st.expander("Sources"):
            for h in hits:
                st.markdown(f"**[{h.rank}] {h.source}, p. {h.page}** (similarity {h.score:.2f})")
                st.caption(h.text[:500] + ("..." if len(h.text) > 500 else ""))
