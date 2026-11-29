# Document Q&A with sources (RAG)

A small retrieval-augmented generation (RAG) pipeline over German or English documents. It answers
questions **only from the indexed documents**, cites the passages it used (file and page), and says so
when the documents do not contain the answer. It ships with an **evaluation harness** so every design
choice (chunk size, top-k) is measured instead of guessed.

```
PDF / TXT / MD
   │  load + clean (re-join hyphenated words, collapse whitespace)
   ▼
page-aware chunking (N words, overlap) ──► OpenAI embeddings ──► Chroma (cosine)
                                                                    │
question ──► embed ──► top-k passages ──► chat model (answer + [n] citations, or NOT_IN_DOCUMENTS)
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env            # add your OPENAI_API_KEY

# put your PDFs in data/pdfs/ (see data/README.md)
python -m rag.cli ingest --docs data/pdfs --chunk-words 200
python -m rag.cli ask "Your question in German or English"
streamlit run app.py            # chat UI with expandable sources
```

Model names are configurable in `.env` (`EMBED_MODEL`, `CHAT_MODEL`).

### Running fully locally and free (Ollama)

The pipeline talks to any OpenAI-compatible endpoint, so it can run on local models without an API key or cost,
and without document text leaving your machine:

```bash
ollama pull bge-m3          # multilingual embeddings
ollama pull llama3.1:8b     # chat model (use a smaller one such as llama3.2:3b on low-RAM machines)
```

Then set `OPENAI_BASE_URL=http://localhost:11434/v1`, `OPENAI_API_KEY=ollama`, `EMBED_MODEL=bge-m3` and
`CHAT_MODEL=llama3.1:8b` in `.env`. Re-run `ingest` after changing the embedding model. Local models are slower, and
smaller ones follow the citation and abstention rules less reliably, which the evaluation will show.

## Evaluation

Write 25 or more questions in `eval/questions.jsonl` (see `eval/questions.example.jsonl`):

```json
{"question": "...", "expected_source": "file.pdf", "expected_pages": [3, 4]}
{"question": "A question the documents cannot answer", "answerable": false}
```

```bash
python -m rag.evaluate --questions eval/questions.jsonl --chunk-words 100 200 400 --k 1 3 5 --generate --judge
```

This writes to `eval/results/`:

- `results.md`: hit@k and MRR per chunk size, plus abstention, citation and (LLM-judged) faithfulness counts
- `failures.md`: every question whose expected page was not retrieved, with what was retrieved instead
- `answers.jsonl`: all generated answers, for manual review

### Results

> Replace this section with the numbers from your own run (copy from `eval/results/results.md`).
> Keep the counts (for example 21/25), because small samples should not be presented as percentages alone.

| chunk words | hit@1 | hit@3 | hit@5 | MRR |
| --- | --- | --- | --- | --- |
| _fill in_ | | | | |

Failure analysis (3 examples from `failures.md` and what you think caused them): _fill in_

## Design decisions

- **Chunks never cross page boundaries.** Every citation has an exact page number, at the cost of splitting
  some passages that span pages.
- **Cosine similarity in Chroma**, with embeddings supplied by the pipeline, so the embedding model can be swapped.
- **One collection per chunk size and embedder**, which allows fair comparisons in the evaluation.
- **Explicit abstention.** The model must answer `NOT_IN_DOCUMENTS` when the passages do not support an answer,
  and the evaluation measures this with unanswerable questions.
- **Prompt-injection hygiene.** Retrieved passages are described to the model as data, not instructions.
- **Offline test mode.** A deterministic hash embedder and a fake chat client let the full pipeline run in
  tests and CI without an API key. It is not meant to give good retrieval quality.

## Limitations (known, and good next steps)

- Retrieval is dense-only. Hybrid search (BM25 plus embeddings) and a reranker would likely help with exact terms
  such as paragraph numbers or legal references.
- Scanned PDFs have no text layer and need OCR. The ingest step warns about pages without extractable text.
- Tables in PDFs are flattened to text.
- The LLM faithfulness judge is a rough signal. Hand-review `answers.jsonl` before trusting any number.
- No conversation memory: each question is answered independently.

## Data protection

When using a hosted LLM API, text from your documents leaves your machine. Do not index confidential or
personal client data without a data processing agreement, a suitable region, and a clear legal basis. For such
data, consider a self-hosted model or an EU-hosted endpoint. Never commit documents or API keys
(`data/pdfs/`, `.env` and `chroma_db/` are git-ignored).

## Project layout

```
src/rag/
  ingest.py      load, clean, chunk, embed, index
  retrieve.py    top-k vector search
  generate.py    cited answers, abstention, LLM judge
  evaluate.py    hit@k / MRR / failures / generation checks
  embeddings.py  OpenAI embedder and offline hash embedder
  cli.py         ingest and ask commands
app.py           Streamlit UI
tests/           offline tests (python -m pytest)
```
