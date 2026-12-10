"""Measure the quality of generated answers, not just retrieval.

Run from the project root:
    python -m scripts.eval_answers                 (28 answerable + 8 unanswerable)
    python -m scripts.eval_answers --limit 5       (quick check, first 5 of each)

What it measures:
- Answerable questions (eval/questions.json):
    answered   : the model gave an answer instead of refusing
    cited      : the answer contains at least one valid [n] citation
    grounded   : the answer cites a source from a file marked relevant
    invalid    : citations to source numbers that don't exist
- Unanswerable questions (eval/unanswerable.json):
    refused    : the model correctly said it couldn't find the answer
- Speed: time to retrieve, time until the first words, total time.
- Score separation: the best reranker score for answerable vs
  unanswerable questions, to help you choose MIN_RERANK_SCORE.

The full answers are saved too. READ THEM: numbers can't tell you whether
an answer is actually correct and well written. That is Phase 4's job.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from generation.answerer import Answerer
from generation.prompt import source_label
from scripts.evaluate import is_relevant

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "eval" / "results"


def pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole * 100:.0f}%)" if whole else "n/a"


def spread(values: list[float]) -> str:
    if not values:
        return "n/a"
    return f"min {min(values):.2f} / median {statistics.median(values):.2f} / max {max(values):.2f}"


def build_report(records: list[dict], answerer: Answerer, seconds: float) -> str:
    answerable = [r for r in records if r["type"] != "unanswerable"]
    unanswerable = [r for r in records if r["type"] == "unanswerable"]
    answered = [r for r in answerable if not r["refused"]]

    lines = [
        f"# Answer evaluation, {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Setup: {answerer.experiment}, mode {answerer.mode}, model {answerer.generator.model}, "
        f"MIN_RERANK_SCORE {answerer.min_rerank_score}. Took {seconds:.0f}s.",
        "",
        f"## Answerable questions ({len(answerable)})",
        "",
        f"- Answered (not refused): {pct(len(answered), len(answerable))}",
        f"- Answered with at least one valid citation: "
        f"{pct(sum(1 for r in answered if r['cited']), len(answerable))}",
        f"- Cited a source from a relevant file (grounded): "
        f"{pct(sum(1 for r in answered if r['grounded']), len(answerable))}",
        f"- Answers with invalid citation numbers: "
        f"{sum(1 for r in answered if r['invalid_citations'])}",
    ]
    wrongly_refused = [r for r in answerable if r["refused"]]
    if wrongly_refused:
        lines += ["", "Refused although the docs cover it:"]
        lines += [f"- {r['id']} \"{r['question']}\" (best score {r['top_score']:.2f}, "
                  f"{'gate' if r['gated'] else 'LLM'})" for r in wrongly_refused]
    ungrounded = [r for r in answered if not r["grounded"]]
    if ungrounded:
        lines += ["", "Answered without citing a relevant file (check these by reading them):"]
        lines += [f"- {r['id']} \"{r['question']}\": cited {', '.join(r['cited_files']) or 'nothing'}"
                  for r in ungrounded]

    lines += [
        "",
        f"## Unanswerable questions ({len(unanswerable)})",
        "",
        f"- Correctly refused: {pct(sum(1 for r in unanswerable if r['refused']), len(unanswerable))}"
        f" (by the score gate: {sum(1 for r in unanswerable if r['gated'])}, by the LLM: "
        f"{sum(1 for r in unanswerable if r['refused'] and not r['gated'])})",
    ]
    made_up = [r for r in unanswerable if not r["refused"]]
    if made_up:
        lines += ["", "Answered anyway (possible made-up answers):"]
        lines += [f"- {r['id']} \"{r['question']}\": {r['answer'][:150]}..." for r in made_up]

    lines += [
        "",
        "## Reranker score of the best source",
        "",
        f"- Answerable:   {spread([r['top_score'] for r in answerable if r['top_score'] is not None])}",
        f"- Unanswerable: {spread([r['top_score'] for r in unanswerable if r['top_score'] is not None])}",
        "",
        "A good MIN_RERANK_SCORE sits between the two groups. If they overlap, "
        "the gate alone can't separate them and the LLM has to do the refusing.",
        "",
        "## Speed (answered questions)",
        "",
        f"- Retrieval: {spread([r['timings']['retrieval_s'] for r in answered])} seconds",
        f"- First words: {spread([r['timings']['first_token_s'] for r in answered if 'first_token_s' in r['timings']])} seconds",
        f"- Total: {spread([r['timings']['total_s'] for r in answered])} seconds",
    ]
    if answered:
        lines.append(
            f"- Tokens per answer (average): {statistics.mean(r['prompt_tokens'] for r in answered):.0f} "
            f"prompt, {statistics.mean(r['output_tokens'] for r in answered):.0f} answer"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    parser.add_argument("--unanswerable", default=str(ROOT / "eval" / "unanswerable.json"))
    parser.add_argument("--limit", type=int, help="only the first N of each file")
    parser.add_argument("--delay", type=float, default=4.0,
                        help="seconds to wait between LLM calls (free-tier rate limits)")
    args = parser.parse_args()

    load_dotenv()
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    questions += json.loads(Path(args.unanswerable).read_text(encoding="utf-8"))
    if args.limit:
        answerable = [q for q in questions if q["type"] != "unanswerable"][: args.limit]
        unanswerable = [q for q in questions if q["type"] == "unanswerable"][: args.limit]
        questions = answerable + unanswerable

    answerer = Answerer()
    started = time.monotonic()
    records = []
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] {q['id']} {q['question']}")
        answer = answerer.ask(q["question"])
        cited_files = [hit.source_path for _, hit in answer.cited_sources]
        records.append({
            "id": q["id"], "type": q["type"], "question": q["question"],
            "answer": answer.text, "refused": answer.refused, "gated": answer.gated,
            "cited": bool(answer.cited), "invalid_citations": answer.invalid_citations,
            "cited_files": cited_files,
            "grounded": any(is_relevant(path, q["relevant"]) for path in cited_files),
            "top_score": answer.top_score,
            "sources": [source_label(hit) for hit in answer.sources],
            "timings": answer.timings,
            "prompt_tokens": answer.prompt_tokens, "output_tokens": answer.output_tokens,
        })
        if not answer.gated and i < len(questions):
            time.sleep(args.delay)
    answerer.close()

    report = build_report(records, answerer, time.monotonic() - started)
    print("\n" + report)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"answers_{datetime.now():%Y-%m-%d_%H%M}"
    (RESULTS_DIR / f"{stamp}.md").write_text(report, encoding="utf-8")
    with open(RESULTS_DIR / f"{stamp}.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved eval/results/{stamp}.md and .jsonl (full answers: read them)")


if __name__ == "__main__":
    main()
