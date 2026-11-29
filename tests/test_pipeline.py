"""Offline tests: the whole pipeline runs with a deterministic hash embedder and a fake chat client."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from rag.embeddings import HashEmbedder
from rag.evaluate import find_failures, load_questions, retrieval_metrics, run_eval
from rag.generate import ABSTAIN_TOKEN, answer
from rag.ingest import build_index, chunk_words, clean_text
from rag.retrieve import get_collection, retrieve

DOCS = {
    "pruefung.txt": (
        "Die Anmeldung zur Pruefung erfolgt im Online-Portal bis zum 15. Mai. "
        "Eine Abmeldung von der Pruefung ist bis eine Woche vor dem Termin moeglich. "
        "Bei Krankheit muss ein aerztliches Attest vorgelegt werden."
    ),
    "steuer.txt": (
        "Die Umsatzsteuer betraegt im Regelfall neunzehn Prozent. "
        "Fuer bestimmte Lebensmittel gilt ein ermaessigter Steuersatz. "
        "Die Voranmeldung der Umsatzsteuer erfolgt monatlich oder vierteljaehrlich."
    ),
    "datenschutz.txt": (
        "Personenbezogene Daten duerfen nur mit Rechtsgrundlage verarbeitet werden. "
        "Betroffene haben ein Recht auf Auskunft und Loeschung ihrer Daten. "
        "Verstoesse muessen innerhalb von 72 Stunden der Aufsichtsbehoerde gemeldet werden."
    ),
}


@pytest.fixture()
def docs_dir(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    for name, text in DOCS.items():
        (d / name).write_text(text, encoding="utf-8")
    return d


def test_clean_text_joins_hyphenated_words_and_collapses_whitespace():
    assert clean_text("Aus-\nbildung  und\n\nStudium") == "Ausbildung und Studium"


def test_chunk_words_overlap_and_coverage():
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_words(text, size=4, overlap=1)
    assert chunks[0] == "w0 w1 w2 w3"
    assert chunks[1].startswith("w3")  # overlap of one word
    assert chunks[-1].endswith("w9")  # nothing is lost at the end


def test_chunk_words_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_words("a b c", size=2, overlap=2)


def test_index_and_retrieve_finds_right_document(docs_dir, tmp_path):
    emb = HashEmbedder()
    stats = build_index(docs_dir, tmp_path / "db", emb, chunk_size=50, overlap=10)
    assert stats["documents"] == 3 and stats["chunks"] >= 3
    col = get_collection(tmp_path / "db", stats["collection"])
    hits = retrieve("Wie hoch ist die Umsatzsteuer", emb, col, k=3)
    assert hits[0].source == "steuer.txt"
    assert hits[0].page == 1 and 0 < hits[0].score <= 1.0


def test_metrics_and_failures():
    from rag.retrieve import Hit

    questions = [
        {"question": "q1", "expected_source": "a.pdf", "expected_pages": [2]},
        {"question": "q2", "expected_source": "b.pdf"},
        {"question": "q3", "answerable": False},
    ]
    hits = [
        [Hit(1, "x", "z.pdf", 1, 0.9), Hit(2, "x", "a.pdf", 2, 0.8)],  # match at rank 2
        [Hit(1, "x", "z.pdf", 1, 0.9), Hit(2, "x", "a.pdf", 1, 0.8)],  # no match
        [Hit(1, "x", "z.pdf", 1, 0.9)],
    ]
    m = retrieval_metrics(questions, hits, [1, 2])
    assert m["n"] == 2 and m["hit@1"] == 0 and m["hit@2"] == 1
    assert m["mrr"] == pytest.approx(0.25)  # (1/2 + 0) / 2
    assert [f["question"] for f in find_failures(questions, hits, 2)] == ["q2"]


class FakeClient:
    """Mimics client.chat.completions.create(...) and returns a canned reply."""

    def __init__(self, reply: str):
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def test_answer_extracts_citations_and_handles_abstention(docs_dir, tmp_path):
    emb = HashEmbedder()
    stats = build_index(docs_dir, tmp_path / "db", emb, chunk_size=50, overlap=10)
    col = get_collection(tmp_path / "db", stats["collection"])
    hits = retrieve("Umsatzsteuer", emb, col, k=3)

    cited = answer("Wie hoch ist die Umsatzsteuer?", hits, FakeClient("Neunzehn Prozent [1]."))
    assert not cited.abstained and [h.rank for h in cited.cited] == [1]

    abstained = answer("Wer gewinnt die WM?", hits, FakeClient(ABSTAIN_TOKEN))
    assert abstained.abstained and abstained.text == ""


def test_run_eval_end_to_end(docs_dir, tmp_path):
    qfile = tmp_path / "q.jsonl"
    qfile.write_text(
        "\n".join(json.dumps(q) for q in [
            {"question": "Bis wann ist die Anmeldung zur Pruefung?", "expected_source": "pruefung.txt"},
            {"question": "Wie hoch ist die Umsatzsteuer?", "expected_source": "steuer.txt"},
            {"question": "Wer gewinnt die Weltmeisterschaft?", "answerable": False},
        ]), encoding="utf-8")
    result = run_eval(docs_dir, tmp_path / "db", load_questions(qfile), HashEmbedder(),
                      chunk_sizes=[20, 50], overlap_ratio=0.2, ks=[1, 3], out_dir=tmp_path / "out",
                      generate=True, judge=True, client=FakeClient(ABSTAIN_TOKEN))
    assert (tmp_path / "out" / "results.md").exists()
    assert (tmp_path / "out" / "failures.md").exists()
    assert result["best"] in (20, 50)
    gen = result["generation"]
    assert gen["unanswerable"] == 1 and gen["correct_abstentions"] == 1
    assert gen["false_abstentions"] == 2  # the fake client always abstains
