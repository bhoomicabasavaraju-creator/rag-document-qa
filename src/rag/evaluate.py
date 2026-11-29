"""Evaluation harness.

Retrieval is measured on a hand-written question set (hit@k, MRR) for several chunk sizes.
Optional generation checks measure abstention behaviour, citation presence and (LLM-judged,
therefore rough) faithfulness. Outputs are written to eval/results/.

    python -m rag.evaluate --docs data/pdfs --questions eval/questions.jsonl \
        --chunk-words 100 200 400 --k 1 3 5 --generate --judge

Question file: one JSON object per line.
    {"question": "...", "expected_source": "file.pdf", "expected_pages": [3, 4]}
    {"question": "...", "answerable": false}          # must be answered with an abstention
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import get_settings
from .embeddings import Embedder, make_embedder
from .generate import answer, judge_faithfulness, make_client
from .ingest import build_index
from .retrieve import Hit, get_collection, retrieve_many


def load_questions(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(json.loads(line))
    return rows


def is_match(hit: Hit, q: dict) -> bool:
    if hit.source != q.get("expected_source"):
        return False
    pages = q.get("expected_pages")
    return not pages or hit.page in pages


def retrieval_metrics(questions: list[dict], all_hits: list[list[Hit]], ks: list[int]) -> dict:
    pairs = [(q, h) for q, h in zip(questions, all_hits) if q.get("answerable", True)]
    n = len(pairs)
    result: dict = {"n": n}
    for k in ks:
        result[f"hit@{k}"] = sum(any(is_match(h, q) for h in hits[:k]) for q, hits in pairs)
    rr = 0.0
    for q, hits in pairs:
        for h in hits:
            if is_match(h, q):
                rr += 1.0 / h.rank
                break
    result["mrr"] = rr / n if n else 0.0
    return result


def find_failures(questions: list[dict], all_hits: list[list[Hit]], k: int) -> list[dict]:
    out = []
    for q, hits in zip(questions, all_hits):
        if q.get("answerable", True) and not any(is_match(h, q) for h in hits[:k]):
            out.append({"question": q["question"], "expected": (q.get("expected_source"), q.get("expected_pages")),
                        "retrieved": [(h.source, h.page, round(h.score, 3)) for h in hits[:3]]})
    return out


def generation_eval(questions, all_hits, k, client, judge: bool) -> tuple[dict, list[dict]]:
    records = []
    for q, hits in zip(questions, all_hits):
        hits = hits[:k]
        ans = answer(q["question"], hits, client)
        rec = {"question": q["question"], "answerable": q.get("answerable", True), "abstained": ans.abstained,
               "answer": ans.text, "cited": [(h.source, h.page) for h in ans.cited]}
        if judge and not ans.abstained:
            rec["faithful"] = judge_faithfulness(q["question"], ans, hits, client)
        records.append(rec)
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    answered = [r for r in answerable if not r["abstained"]]
    summary = {
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "false_abstentions": sum(r["abstained"] for r in answerable),
        "correct_abstentions": sum(r["abstained"] for r in unanswerable),
        "answers_with_citation": sum(bool(r["cited"]) for r in answered),
        "answered": len(answered),
    }
    if judge:
        summary["judged_faithful"] = sum(bool(r.get("faithful")) for r in answered)
    return summary, records


def _frac(x: int, n: int) -> str:
    return f"{x}/{n} ({100 * x / n:.0f}%)" if n else "n/a"


def run_eval(docs_dir: Path, persist_dir: Path, questions: list[dict], embedder: Embedder,
             chunk_sizes: list[int], overlap_ratio: float, ks: list[int], out_dir: Path,
             generate: bool = False, judge: bool = False, client=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qtexts = [q["question"] for q in questions]
    runs = []
    for size in chunk_sizes:
        overlap = int(size * overlap_ratio)
        stats = build_index(docs_dir, persist_dir, embedder, size, overlap)
        col = get_collection(persist_dir, stats["collection"])
        hits = retrieve_many(qtexts, embedder, col, max(ks))
        runs.append({"size": size, "overlap": overlap, "chunks": stats["chunks"],
                     "metrics": retrieval_metrics(questions, hits, ks), "hits": hits})

    top = f"hit@{max(ks)}"
    best = max(runs, key=lambda r: (r["metrics"][top], r["metrics"]["mrr"]))

    lines = ["# Retrieval results", "",
             f"Embedder: `{embedder.name}`. Questions: {runs[0]['metrics']['n']} answerable. "
             "Small samples: read these as indicative, not statistically significant.", "",
             "| chunk words | overlap | chunks | " + " | ".join(f"hit@{k}" for k in ks) + " | MRR |",
             "| --- | --- | --- | " + " | ".join("---" for _ in ks) + " | --- |"]
    for r in runs:
        m = r["metrics"]
        cells = " | ".join(_frac(m[f"hit@{k}"], m["n"]) for k in ks)
        lines.append(f"| {r['size']} | {r['overlap']} | {r['chunks']} | {cells} | {m['mrr']:.3f} |")
    lines += ["", f"Best configuration by {top}, then MRR: **{best['size']} words**."]

    summary = None
    if generate:
        client = client or make_client()
        summary, records = generation_eval(questions, best["hits"], max(ks), client, judge)
        (out_dir / "answers.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
        lines += ["", f"# Generation checks (chunk size {best['size']}, k={max(ks)})", "",
                  f"- False abstentions on answerable questions: {_frac(summary['false_abstentions'], summary['answerable'])}",
                  f"- Correct abstentions on unanswerable questions: {_frac(summary['correct_abstentions'], summary['unanswerable'])}",
                  f"- Answers with at least one citation: {_frac(summary['answers_with_citation'], summary['answered'])}"]
        if judge:
            lines.append(f"- Judged faithful by an LLM (rough signal): {_frac(summary['judged_faithful'], summary['answered'])}")
        lines.append("\nReview `answers.jsonl` by hand: automatic judges are not ground truth.")

    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fails = find_failures(questions, best["hits"], max(ks))
    fl = [f"# Retrieval failures (chunk size {best['size']}, top-{max(ks)})", ""]
    for f in fails:
        fl += [f"- **{f['question']}**", f"  - expected: {f['expected']}", f"  - retrieved: {f['retrieved']}"]
    if not fails:
        fl.append("None on this question set.")
    (out_dir / "failures.md").write_text("\n".join(fl) + "\n", encoding="utf-8")

    return {"runs": runs, "best": best["size"], "failures": fails, "generation": summary}


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docs", type=Path, default=s.docs_dir)
    p.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    p.add_argument("--chunk-words", type=int, nargs="+", default=[100, 200, 400])
    p.add_argument("--overlap-ratio", type=float, default=0.2)
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--embedder", default="openai", choices=["openai", "hash"])
    p.add_argument("--generate", action="store_true", help="also test answers and abstention (uses the chat model)")
    p.add_argument("--judge", action="store_true", help="LLM-judged faithfulness (needs --generate)")
    p.add_argument("--out", type=Path, default=Path("eval/results"))
    a = p.parse_args(argv)
    result = run_eval(a.docs, s.persist_dir, load_questions(a.questions), make_embedder(a.embedder),
                      a.chunk_words, a.overlap_ratio, sorted(a.k), a.out, a.generate, a.judge and a.generate)
    print(f"Done. Best chunk size: {result['best']} words. See {a.out}/results.md and failures.md")


if __name__ == "__main__":
    main()
