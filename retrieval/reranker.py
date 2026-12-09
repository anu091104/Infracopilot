"""Second-stage reranking with a cross-encoder.

Concepts:
- The embedding model is a "bi-encoder": it turns the question and each
  chunk into vectors SEPARATELY, then compares the vectors. Fast, because
  chunk vectors are computed once in advance, but the model never sees
  the question and the chunk together.
- A cross-encoder reads the question and one chunk TOGETHER and outputs a
  relevance score. Much more accurate, but far too slow to run on every
  chunk. So: retrieve ~20 candidates cheaply, then rerank only those.
  This "retrieve, then rerank" pattern is standard in production search.
"""
from __future__ import annotations

import os
from dataclasses import replace

from .methods import Hit

DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # about 80 MB, fast on CPU


def rerank_input(hit: Hit) -> str:
    """Same contextual header idea as in ingestion: title and section first."""
    header = hit.title if not hit.section else f"{hit.title} > {hit.section}"
    return f"{header}\n\n{hit.content}"


class Reranker:
    def __init__(self, model_name: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name or os.getenv("RERANK_MODEL", DEFAULT_MODEL)
        cache_dir = os.getenv("LOCAL_MODEL_CACHE", "models_cache")
        print(f"Loading reranker {self.model_name} (downloads once to {cache_dir})")
        self.model = TextCrossEncoder(model_name=self.model_name, cache_dir=cache_dir)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        scores = list(self.model.rerank(query, [rerank_input(h) for h in hits]))
        ranked = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)
        return [replace(hit, score=float(score)) for hit, score in ranked]
