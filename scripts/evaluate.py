"""Measure retrieval quality on the question set in eval/questions.json.

Run from the project root:
    python -m scripts.evaluate
    python -m scripts.evaluate --experiments markdown_512_64_local --modes vector,keyword
    python -m scripts.evaluate --verbose

Concepts:
- We judge at the FILE level: a search result is "right" if it comes from
  one of the files listed as relevant for that question. Several files
  can be relevant, because real questions often have more than one good
  source.
- Results are turned into a list of distinct files in rank order, so a
  file appearing twice does not take two slots.
- Hit@k: share of questions whose first relevant file is in the top k.
- MRR (mean reciprocal rank): average of 1/rank of the first relevant
  file (1st = 1.0, 2nd = 0.5, 3rd = 0.33, not in top 10 = 0). It rewards
  putting the right file higher, not just somewhere in the top k.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from retrieval.methods import Hit
from retrieval.retriever import MODES, Retriever

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = ROOT / "eval" / "questions.json"
RESULTS_DIR = ROOT / "eval" / "results"
DEFAULT_EXPERIMENTS = "markdown_512_64_local,recursive_512_64_local"
MAX_RANK = 10


def document_ranking(hits: list[Hit]) -> list[str]:
    """Distinct source files, in the order they first appear."""
    seen: list[str] = []
    for hit in hits:
        if hit.source_path not in seen:
            seen.append(hit.source_path)
    return seen


def is_relevant(source_path: str, relevant: list[str]) -> bool:
    # Stored paths look like "kubernetes/configuration/secret.md", while the
    # question file lists "configuration/secret.md". Match on whole path parts.
    return any(source_path == r or source_path.endswith("/" + r) for r in relevant)


def first_relevant_rank(documents: list[str], relevant: list[str]) -> int | None:
    for rank, path in enumerate(documents[:MAX_RANK], start=1):
        if is_relevant(path, relevant):
            return rank
    return None


def summarise(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks) or 1
    return {
        "hit@1": sum(1 for r in ranks if r and r <= 1) / n,
        "hit@3": sum(1 for r in ranks if r and r <= 3) / n,
        "hit@5": sum(1 for r in ranks if r and r <= 5) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def build_report(records: list[dict], experiments: list[str], modes: list[str],
                 questions: list[dict], seconds: float) -> str:
    types = sorted({q["type"] for q in questions})
    type_counts = {t: sum(1 for q in questions if q["type"] == t) for t in types}
    lines = [
        f"# Retrieval evaluation, {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"{len(questions)} questions, file-level relevance, ranks counted up to {MAX_RANK}. "
        f"Took {seconds:.0f}s.",
        "",
        f"Reranker: {os.getenv('RERANK_MODEL', 'Xenova/ms-marco-MiniLM-L-6-v2')}",
    ]

    for experiment in experiments:
        rows = [r for r in records if r["experiment"] == experiment]
        lines += ["", f"## {experiment}", "",
                  "| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@10 |",
                  "|------|-------|-------|-------|--------|"]
        for mode in modes:
            s = summarise([r["rank"] for r in rows if r["mode"] == mode])
            lines.append(f"| {mode} | {pct(s['hit@1'])} | {pct(s['hit@3'])} | "
                         f"{pct(s['hit@5'])} | {s['mrr']:.2f} |")

        lines += ["", "Hit@3 by question type:", "",
                  "| Mode | " + " | ".join(f"{t} ({type_counts[t]})" for t in types) + " |",
                  "|------|" + "|".join("---" for _ in types) + "|"]
        for mode in modes:
            cells = []
            for t in types:
                ranks = [r["rank"] for r in rows if r["mode"] == mode and r["type"] == t]
                cells.append(pct(summarise(ranks)["hit@3"]))
            lines.append(f"| {mode} | " + " | ".join(cells) + " |")

        best_mode = modes[-1]
        misses = [r for r in rows if r["mode"] == best_mode and not (r["rank"] and r["rank"] <= 3)]
        lines += ["", f"Misses for '{best_mode}' (right file not in top 3):", ""]
        if not misses:
            lines.append("- none")
        for r in misses:
            got = ", ".join(r["top3"]) or "no results"
            lines.append(f"- {r['id']} \"{r['question']}\": rank {r['rank'] or '>10'}; top 3 were: {got}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default=DEFAULT_EXPERIMENTS, help="comma-separated")
    parser.add_argument("--modes", default=",".join(MODES), help="comma-separated")
    parser.add_argument("--questions", default=str(QUESTIONS_FILE))
    parser.add_argument("--verbose", action="store_true", help="print every question's rank")
    args = parser.parse_args()

    load_dotenv()
    experiments = [e.strip() for e in args.experiments.split(",") if e.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))

    retriever = Retriever()
    started = time.monotonic()

    # Embed each question once and reuse it for every experiment and mode.
    query_vectors: dict[str, object] = {}
    if {"vector", "hybrid", "rerank"} & set(modes):
        print(f"Embedding {len(questions)} questions ...")
        for q in questions:
            query_vectors[q["id"]] = retriever.embed_query(q["question"])

    records: list[dict] = []
    for experiment in experiments:
        print(f"Evaluating {experiment} ...")
        for q in questions:
            results = retriever.search_modes(
                q["question"], experiment, tuple(modes), query_vectors.get(q["id"])
            )
            for mode in modes:
                documents = document_ranking(results[mode])
                rank = first_relevant_rank(documents, q["relevant"])
                records.append({
                    "experiment": experiment, "mode": mode, "id": q["id"], "type": q["type"],
                    "question": q["question"], "rank": rank, "top3": documents[:3],
                })
                if args.verbose:
                    print(f"  {q['id']:<4} {mode:<8} rank {rank or '>10'}")
    retriever.close()

    seconds = time.monotonic() - started
    report = build_report(records, experiments, modes, questions, seconds)
    print("\n" + report)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y-%m-%d_%H%M}"
    (RESULTS_DIR / f"{stamp}.md").write_text(report, encoding="utf-8")
    (RESULTS_DIR / f"{stamp}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved eval/results/{stamp}.md and .json")


if __name__ == "__main__":
    main()
