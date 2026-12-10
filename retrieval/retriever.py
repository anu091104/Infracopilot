"""One entry point for every search mode.

    vector  : meaning only (what Phase 1 did)
    keyword : words only
    hybrid  : vector + keyword, merged with Reciprocal Rank Fusion
    rerank  : hybrid candidates, re-scored by a cross-encoder
    boost   : rerank, then chunks containing a code identifier from the
              question (e.g. backoffLimit) moved to the front

The pipeline for "rerank":

    question --+--> vector search  (top 30) --+
               |                              +--> RRF --> top 20 --> cross-encoder --> top k
               +--> keyword search (top 30) --+
"""
from __future__ import annotations

import numpy as np

from ingest.db import Database

from .methods import (
    Hit,
    boost_exact_matches,
    keyword_search,
    reciprocal_rank_fusion,
    supports_iterative_scan,
    vector_search,
)

MODES = ("vector", "keyword", "hybrid", "rerank", "boost")


class Retriever:
    def __init__(self, candidate_k: int = 30, rerank_k: int = 20, rrf_k: int = 60):
        self.candidate_k = candidate_k  # how many each method fetches before fusion
        self.rerank_k = rerank_k        # how many fused candidates the reranker reads
        self.rrf_k = rrf_k
        self.database = Database()
        self._embedder = None           # loaded only when a mode needs it
        self._reranker = None
        self._iterative_scan: bool | None = None

    # Models load lazily, so keyword-only runs need no model at all.
    @property
    def embedder(self):
        if self._embedder is None:
            from ingest.embedder import get_embedder

            self._embedder = get_embedder()
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            from .reranker import Reranker

            self._reranker = Reranker()
        return self._reranker

    def embed_query(self, question: str) -> np.ndarray:
        return self.embedder.embed_query(question)

    def _vector(self, question: str, experiment: str, query_vector: np.ndarray | None) -> list[Hit]:
        if query_vector is None:
            query_vector = self.embed_query(question)
        if self._iterative_scan is None:
            self._iterative_scan = self.database.run(supports_iterative_scan)
        return self.database.run(
            vector_search, query_vector, experiment, self.candidate_k, self._iterative_scan
        )

    def _keyword(self, question: str, experiment: str) -> list[Hit]:
        import psycopg

        try:
            return self.database.run(keyword_search, question, experiment, self.candidate_k)
        except psycopg.errors.UndefinedColumn as exc:
            raise SystemExit(
                "Keyword search needs the content_tsv column. Run: python scripts/init_db.py"
            ) from exc

    def search_modes(
        self,
        question: str,
        experiment: str,
        modes: tuple[str, ...] = MODES,
        query_vector: np.ndarray | None = None,
    ) -> dict[str, list[Hit]]:
        """Run several modes while fetching each candidate list only once.
        Returns full ranked lists (not cut to k), so callers can measure
        rank-based metrics."""
        unknown = set(modes) - set(MODES)
        if unknown:
            raise ValueError(f"Unknown mode(s) {unknown}; choose from {MODES}")

        needs_vector = bool({"vector", "hybrid", "rerank", "boost"} & set(modes))
        needs_keyword = bool({"keyword", "hybrid", "rerank", "boost"} & set(modes))
        vector_hits = self._vector(question, experiment, query_vector) if needs_vector else []
        keyword_hits = self._keyword(question, experiment) if needs_keyword else []

        results: dict[str, list[Hit]] = {}
        if "vector" in modes:
            results["vector"] = vector_hits
        if "keyword" in modes:
            results["keyword"] = keyword_hits
        if {"hybrid", "rerank", "boost"} & set(modes):
            fused = reciprocal_rank_fusion([vector_hits, keyword_hits], k=self.rrf_k)
            if "hybrid" in modes:
                results["hybrid"] = fused
            if {"rerank", "boost"} & set(modes):
                reranked = self.reranker.rerank(question, fused[: self.rerank_k])
                if "rerank" in modes:
                    results["rerank"] = reranked
                if "boost" in modes:
                    results["boost"] = boost_exact_matches(question, reranked)
        return results

    def search(self, question: str, experiment: str, mode: str = "rerank") -> list[Hit]:
        return self.search_modes(question, experiment, (mode,))[mode]

    def close(self) -> None:
        self.database.close()
