"""Talk to the LLM (Gemini) and stream its answer.

Concepts:
- Streaming: the API sends the answer in small pieces as it is generated,
  so the user sees text after ~1 second instead of waiting for the whole
  answer. "Time to first token" is the latency users actually feel.
- Temperature 0: always pick the most likely next word. For factual,
  grounded answers we want consistency, not creativity.
- Retries only before the first piece arrives: once text has been shown
  to the user, retrying would print the answer twice.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Iterator

DEFAULT_MODEL = "gemini-2.5-flash-lite"
RETRYABLE_CODES = {429, 500, 502, 503, 504}


@dataclass
class Usage:
    prompt_tokens: int = 0
    output_tokens: int = 0
    extra: dict = field(default_factory=dict)


class GeminiGenerator:
    def __init__(self, model: str | None = None, max_retries: int = 5):
        from google import genai

        self.model = model or os.getenv("GENERATION_MODEL", DEFAULT_MODEL)
        self.max_retries = max_retries
        self.client = genai.Client()  # reads GEMINI_API_KEY
        self.last_usage = Usage()

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            max_output_tokens=1024,
        )
        for attempt in range(self.max_retries):
            started = False
            try:
                for chunk in self.client.models.generate_content_stream(
                    model=self.model, contents=user_prompt, config=config
                ):
                    if chunk.usage_metadata:
                        self.last_usage = Usage(
                            prompt_tokens=chunk.usage_metadata.prompt_token_count or 0,
                            output_tokens=chunk.usage_metadata.candidates_token_count or 0,
                        )
                    if chunk.text:
                        started = True
                        yield chunk.text
                return
            except errors.APIError as exc:
                message = str(exc).lower()
                if exc.code == 404:
                    raise SystemExit(
                        f"Model '{self.model}' was not found. Set GENERATION_MODEL in .env to a "
                        "model listed in Google AI Studio."
                    ) from exc
                if "per day" in message:
                    raise SystemExit(
                        "Gemini daily free-tier quota used up for this model. Try again tomorrow, "
                        "or set GENERATION_MODEL to another model."
                    ) from exc
                if started or exc.code not in RETRYABLE_CODES or attempt == self.max_retries - 1:
                    raise
                wait = min(60, max(5, 2 ** attempt * 5))
                print(f"\n  ~ LLM returned {exc.code}, retrying in {wait}s")
                time.sleep(wait)
