"""Retrieve, then generate: the full question-answering pipeline.

    question
      -> Retriever (best Phase 2 setup: recursive_512 + hybrid + rerank + boost)
      -> confidence gate: is the best source relevant enough?
           no  -> refuse without calling the LLM (fast, free, no made-up answer)
           yes -> top 5 sources (max 2 per file) -> prompt -> LLM (streamed)
      -> parse citations [n] -> list the sources actually used

Concepts:
- Confidence gate: the reranker gives every chunk a relevance score. If
  even the best chunk scores low, the docs probably don't cover the
  question, and asking the LLM anyway invites a made-up answer.
  MIN_RERANK_SCORE sets the bar; tune it with scripts/eval_answers.py.
- Citation checking: the model's [n] markers are parsed and checked
  against the sources it was actually given. A citation to a number that
  doesn't exist is a sign the model is inventing.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Iterator

from retrieval.methods import Hit, limit_per_document
from retrieval.retriever import Retriever

from .llm import GeminiGenerator
from .prompt import REFUSAL, SYSTEM_PROMPT, build_user_prompt

CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    question: str
    text: str = ""
    sources: list[Hit] = field(default_factory=list)   # what the LLM was given
    cited: list[int] = field(default_factory=list)     # valid [n] it used
    invalid_citations: list[int] = field(default_factory=list)
    refused: bool = False
    gated: bool = False                                # refused before calling the LLM
    top_score: float | None = None
    timings: dict[str, float] = field(default_factory=dict)
    prompt_tokens: int = 0
    output_tokens: int = 0

    @property
    def cited_sources(self) -> list[tuple[int, Hit]]:
        return [(n, self.sources[n - 1]) for n in self.cited]


def parse_citations(text: str, source_count: int) -> tuple[list[int], list[int]]:
    numbers = []
    for match in CITATION_RE.findall(text):
        number = int(match)
        if number not in numbers:
            numbers.append(number)
    valid = [n for n in numbers if 1 <= n <= source_count]
    invalid = [n for n in numbers if not 1 <= n <= source_count]
    return valid, invalid


class Answerer:
    def __init__(self, experiment: str | None = None, top_k: int = 5, max_per_doc: int = 2):
        self.experiment = experiment or os.getenv("ANSWER_EXPERIMENT", "recursive_512_64_local")
        self.mode = os.getenv("ANSWER_MODE", "boost")
        self.min_rerank_score = float(os.getenv("MIN_RERANK_SCORE", "-5"))
        self.top_k = top_k
        self.max_per_doc = max_per_doc
        self.retriever = Retriever()
        self.generator = GeminiGenerator()

    def stream(self, question: str, answer: Answer) -> Iterator[str]:
        """Yields answer text as it arrives and fills in `answer` as it goes,
        so callers can print live and still get the full record at the end."""
        start = time.perf_counter()
        hits = self.retriever.search(question, self.experiment, self.mode)
        sources = limit_per_document(hits, self.max_per_doc)[: self.top_k]
        answer.timings["retrieval_s"] = time.perf_counter() - start
        answer.sources = sources
        answer.top_score = max((h.score for h in sources), default=None)

        # The gate only makes sense for reranker scores (rerank/boost modes).
        gate_applies = self.mode in ("rerank", "boost")
        if not sources or (gate_applies and answer.top_score < self.min_rerank_score):
            answer.text, answer.refused, answer.gated = REFUSAL, True, True
            answer.timings["total_s"] = time.perf_counter() - start
            yield REFUSAL
            return

        prompt = build_user_prompt(question, sources)
        llm_start = time.perf_counter()
        pieces = []
        for piece in self.generator.stream(SYSTEM_PROMPT, prompt):
            if not pieces:
                answer.timings["first_token_s"] = time.perf_counter() - start
            pieces.append(piece)
            yield piece

        answer.text = "".join(pieces).strip()
        answer.timings["generation_s"] = time.perf_counter() - llm_start
        answer.timings["total_s"] = time.perf_counter() - start
        answer.prompt_tokens = self.generator.last_usage.prompt_tokens
        answer.output_tokens = self.generator.last_usage.output_tokens
        answer.refused = REFUSAL.lower().rstrip(".") in answer.text.lower()
        answer.cited, answer.invalid_citations = parse_citations(answer.text, len(sources))

    def ask(self, question: str) -> Answer:
        answer = Answer(question=question)
        for _ in self.stream(question, answer):
            pass
        return answer

    def close(self) -> None:
        self.retriever.close()
