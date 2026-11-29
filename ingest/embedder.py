"""Turn text into vectors. Two interchangeable providers:

- local  : BAAI/bge-base-en-v1.5 running on your own CPU via fastembed.
           Free, no rate limits, no internet needed after the first download.
- gemini : Google's gemini-embedding-001 API. Strong quality, but the free
           tier allows about 100 texts per minute and 1,000 per day.

Pick one with EMBED_PROVIDER in .env. Both return 768 numbers per text, so
they fit the same vector(768) column.

Concepts:
- Documents and queries are embedded differently (asymmetric retrieval):
  Gemini uses task types, BGE uses an instruction prefix on queries.
- Vectors are L2-normalised so cosine similarity behaves correctly.
- Vectors from two different models are NOT comparable. That is why the
  provider name is part of every experiment label.
- APIs rate-limit you: throttle on your side, retry with backoff.
"""
from __future__ import annotations

import os
import time
from collections import deque

import numpy as np

PROVIDERS = ("local", "gemini")


def get_provider() -> str:
    provider = os.getenv("EMBED_PROVIDER", "local").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"EMBED_PROVIDER must be one of {PROVIDERS}, got {provider!r}")
    return provider


def get_embedder():
    return LocalEmbedder() if get_provider() == "local" else GeminiEmbedder()


def _normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


# ------------------------------------------------------------------ local

class LocalEmbedder:
    MODEL = "BAAI/bge-base-en-v1.5"
    # BGE models are trained to expect this instruction before short queries.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, batch_size: int = 32):
        from fastembed import TextEmbedding

        cache_dir = os.getenv("LOCAL_MODEL_CACHE", "models_cache")
        print(f"Loading {self.MODEL} (first run downloads about 210 MB to {cache_dir})")
        self.model = TextEmbedding(model_name=self.MODEL, cache_dir=cache_dir)
        self.batch_size = batch_size
        self.dim = 768
        expected = int(os.getenv("EMBED_DIM", "768"))
        if expected != self.dim:
            raise ValueError(f"{self.MODEL} gives {self.dim} dims but EMBED_DIM is {expected}")

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        vectors = list(self.model.embed(texts, batch_size=self.batch_size))
        return list(_normalise(np.vstack(vectors)))

    def embed_query(self, text: str) -> np.ndarray:
        vector = next(iter(self.model.embed([self.QUERY_PREFIX + text])))
        return _normalise(vector.reshape(1, -1))[0]


# ----------------------------------------------------------------- gemini

class GeminiEmbedder:
    MODEL = "gemini-embedding-001"
    RETRYABLE_CODES = {429, 500, 502, 503, 504}
    WINDOW_SECONDS = 60

    def __init__(self, batch_size: int = 50, max_retries: int = 8):
        from google import genai

        self.dim = int(os.getenv("EMBED_DIM", "768"))
        # Free tier allows about 100 texts per minute; stay a little below it.
        self.max_per_minute = int(os.getenv("EMBED_MAX_PER_MINUTE", "90"))
        self.batch_size = min(batch_size, self.max_per_minute)
        self.max_retries = max_retries
        self.client = genai.Client()  # reads GEMINI_API_KEY from the environment
        self._sent: deque[tuple[float, int]] = deque()  # (timestamp, texts sent)

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def _embed(self, texts: list[str], task_type: str) -> list[np.ndarray]:
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            self._throttle(len(batch))
            response = self._call_with_retry(batch, task_type)
            vectors.extend(_normalise(np.array([item.values for item in response.embeddings])))
        return vectors

    def _throttle(self, count: int) -> None:
        """Sliding-window rate limiter: before sending, check how many texts
        went out in the last 60 seconds and wait if this batch would exceed
        the limit."""
        while True:
            now = time.monotonic()
            while self._sent and now - self._sent[0][0] > self.WINDOW_SECONDS:
                self._sent.popleft()
            used = sum(n for _, n in self._sent)
            if used + count <= self.max_per_minute:
                self._sent.append((now, count))
                return
            wait = self.WINDOW_SECONDS - (now - self._sent[0][0]) + 0.5
            print(f"  ~ rate limit: {used} texts in the last minute, waiting {wait:.0f}s")
            time.sleep(wait)

    def _call_with_retry(self, batch: list[str], task_type: str):
        from google.genai import errors, types

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        for attempt in range(self.max_retries):
            try:
                return self.client.models.embed_content(model=self.MODEL, contents=batch, config=config)
            except errors.APIError as exc:
                if "per day" in str(exc).lower():
                    raise SystemExit(
                        "Gemini daily free-tier quota used up. Re-run tomorrow (finished files "
                        "are skipped), or set EMBED_PROVIDER=local in .env."
                    ) from exc
                if exc.code not in self.RETRYABLE_CODES or attempt == self.max_retries - 1:
                    raise
                wait = min(60, max(10, 2 ** attempt))
                print(f"  ~ API returned {exc.code}, retrying in {wait}s")
                time.sleep(wait)
        raise RuntimeError("unreachable")
