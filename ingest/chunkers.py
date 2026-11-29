"""Three chunking strategies, written by hand so you see how they work.

- fixed:     cut every N tokens, no matter what (the baseline, and the worst)
- recursive: split on paragraphs, then lines, then sentences, then words,
             only going finer when a piece is still too big
- markdown:  split on headings first (keeping the heading path as context),
             then run the recursive splitter inside each section

Concept: retrieval can only return what a chunk contains. Too small and a
chunk loses its context; too big and it mixes topics, which blurs its
embedding. Overlap repeats a little text between neighbouring chunks so a
sentence cut at a boundary still appears whole somewhere.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Rough rule of thumb for English: 1 token is about 4 characters. Good
# enough for sizing chunks; exact token counts are not needed here.
CHARS_PER_TOKEN = 4

RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
STRATEGIES = ("fixed", "recursive", "markdown")


@dataclass
class Chunk:
    index: int
    text: str
    section: str
    token_count: int


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


# ---------------------------------------------------------------- fixed

def split_fixed(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    step = max(1, max_chars - overlap_chars)
    pieces = [text[start:start + max_chars] for start in range(0, len(text), step)]
    return [piece.strip() for piece in pieces if piece.strip()]


# ------------------------------------------------------------ recursive

def _split_pieces(text: str, max_chars: int, separators: list[str]) -> list[str]:
    """Break text into pieces no longer than max_chars, preferring the
    coarsest separator that works."""
    if len(text) <= max_chars:
        return [text]

    separator, finer = separators[0], separators[1:]
    if separator == "":
        return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]

    parts = text.split(separator)
    if len(parts) == 1:
        return _split_pieces(text, max_chars, finer)

    pieces = []
    for i, part in enumerate(parts):
        piece = part + separator if i < len(parts) - 1 else part
        if not piece:
            continue
        if len(piece) > max_chars:
            pieces.extend(_split_pieces(piece, max_chars, finer))
        else:
            pieces.append(piece)
    return pieces


def _merge_pieces(pieces: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    """Greedily pack small pieces into chunks of up to max_chars, carrying
    the last few pieces over to the next chunk as overlap."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for piece in pieces:
        if current and current_len + len(piece) > max_chars:
            chunks.append("".join(current))

            tail: list[str] = []
            tail_len = 0
            for previous in reversed(current):
                if tail_len + len(previous) > overlap_chars:
                    break
                tail.insert(0, previous)
                tail_len += len(previous)
            current, current_len = tail, tail_len

            # Never let overlap push the next chunk over the limit.
            while current and current_len + len(piece) > max_chars:
                current_len -= len(current.pop(0))

        current.append(piece)
        current_len += len(piece)

    if current:
        chunks.append("".join(current))
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def split_recursive(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    pieces = _split_pieces(text, max_chars, RECURSIVE_SEPARATORS)
    return _merge_pieces(pieces, max_chars, overlap_chars)


# ------------------------------------------------------------- markdown

def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading_path, body) pairs, e.g. ("Pods > Pod lifecycle", ...).
    Lines starting with # inside ``` code blocks are not headings."""
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    body: list[str] = []
    in_code_block = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            path = " > ".join(title for _, title in heading_stack)
            sections.append((path, content))
        body.clear()

    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
        match = None if in_code_block else HEADING_RE.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2)
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
        else:
            body.append(line)
    flush()
    return sections


# ---------------------------------------------------------------- entry

def chunk_text(
    text: str,
    strategy: str = "recursive",
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """chunk_size and overlap are in (estimated) tokens."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; pick one of {STRATEGIES}")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    max_chars = chunk_size * CHARS_PER_TOKEN
    overlap_chars = overlap * CHARS_PER_TOKEN

    if strategy == "fixed":
        sections = [("", piece) for piece in split_fixed(text, max_chars, overlap_chars)]
    elif strategy == "recursive":
        sections = [("", piece) for piece in split_recursive(text, max_chars, overlap_chars)]
    else:
        sections = [
            (path, piece)
            for path, body in split_sections(text)
            for piece in split_recursive(body, max_chars, overlap_chars)
        ]

    return [
        Chunk(index=i, text=piece, section=path, token_count=estimate_tokens(piece))
        for i, (path, piece) in enumerate(sections)
    ]
