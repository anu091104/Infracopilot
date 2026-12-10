"""The building blocks of retrieval: two ways to search, one way to merge
them, and one way to stop a single file from taking every slot.

Concepts:
- Vector search finds chunks with similar MEANING. Good at paraphrases
  ("run a task every night" -> CronJob). Weak at exact rare terms.
- Keyword search finds chunks containing the same WORDS. Good at exact
  terms ("backoffLimit", "CrashLoopBackOff"). Weak at different wording.
- Reciprocal Rank Fusion (RRF) merges ranked lists using only the ranks,
  because a cosine similarity and a keyword score are on different scales
  and cannot be added together.
- Filtered approximate search: the HNSW index holds all experiments, so
  "nearest 30 chunks WHERE experiment = X" can come back short. pgvector
  0.8+ can keep scanning until it finds enough (iterative scan).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

import numpy as np
import psycopg


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    source_path: str
    title: str
    section: str
    content: str
    score: float


def _to_hits(rows: list[tuple]) -> list[Hit]:
    return [
        Hit(chunk_id=r[0], source_path=r[1], title=r[2] or "", section=r[3] or "",
            content=r[4], score=float(r[5]))
        for r in rows
    ]


# ------------------------------------------------------------------ vector

def supports_iterative_scan(conn: psycopg.Connection) -> bool:
    version = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    if not version:
        return False
    major, minor = (int(part) for part in version[0].split(".")[:2])
    return (major, minor) >= (0, 8)


def vector_search(
    conn: psycopg.Connection,
    query_vector: np.ndarray,
    experiment: str,
    k: int,
    iterative_scan: bool = False,
) -> list[Hit]:
    # SET LOCAL only lasts for this transaction. SET cannot take query
    # parameters, so the numbers are formatted in directly (they are ints).
    conn.execute(f"SET LOCAL hnsw.ef_search = {max(100, 2 * int(k))}")
    if iterative_scan:
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
    rows = conn.execute(
        """SELECT c.id, d.source_path, d.title, c.section, c.content,
                  1 - (c.embedding <=> %(vec)s) AS similarity
           FROM chunks c
           JOIN documents d ON d.id = c.document_id
           WHERE c.experiment = %(experiment)s
           ORDER BY c.embedding <=> %(vec)s
           LIMIT %(k)s""",
        {"vec": query_vector, "experiment": experiment, "k": k},
    ).fetchall()
    hits = _to_hits(rows)
    # relaxed_order can return results slightly out of order; fix that here.
    return sorted(hits, key=lambda h: h.score, reverse=True)


# ----------------------------------------------------------------- keyword

# Why not just use Postgres's ts_rank_cd? It scores by how OFTEN query
# words appear, but treats every word as equally important. For
# "What is podManagementPolicy?" the query also contains 'pod', which
# appears in hundreds of chunks, so chunks that say "pod" a lot beat the
# one chunk with the rare exact term.
#
# BM25 (the classic search-engine ranking) fixes this with IDF, inverse
# document frequency: a word found in few chunks is worth much more than a
# word found everywhere. We compute IDF for the question's words ourselves:
#
#     idf(word) = ln(1 + (N - df + 0.5) / (df + 0.5))
#     N  = chunks in this experiment, df = chunks containing the word
#
#     score(chunk) = sum of idf(word) for each question word in the chunk
#                    + 0.1 * ts_rank_cd(...)   (tie-breaker: frequency, proximity)
#
# This is a simplified BM25: it keeps the IDF part and leaves out BM25's
# term-frequency saturation and length normalisation.

def _question_lexemes(conn: psycopg.Connection, query: str) -> list[str]:
    """The question's words after the same processing as the chunks:
    normalize_for_search() (see sql/migrations/002_keyword_search.sql), then
    lowercasing, stop-word removal and stemming."""
    return conn.execute(
        """SELECT ARRAY(
               SELECT DISTINCT unnest(tsvector_to_array(
                   to_tsvector('english', normalize_for_search(%s))
               ))
           )""",
        (query,),
    ).fetchone()[0]


def _as_tsquery(lexeme: str) -> str:
    # Quoted so Postgres uses the word as-is (already stemmed) instead of
    # parsing or stemming it a second time.
    return "'" + lexeme.replace("'", "''") + "'"


def keyword_search(conn: psycopg.Connection, query: str, experiment: str, k: int) -> list[Hit]:
    lexemes = _question_lexemes(conn, query)
    if not lexemes:
        return []

    terms = [_as_tsquery(lexeme) for lexeme in lexemes]
    total = conn.execute(
        "SELECT count(*) FROM chunks WHERE experiment = %s", (experiment,)
    ).fetchone()[0]
    doc_freq = conn.execute(
        """SELECT t, (SELECT count(*) FROM chunks
                      WHERE experiment = %s AND content_tsv @@ t::tsquery)
           FROM unnest(%s::text[]) AS t""",
        (experiment, terms),
    ).fetchall()

    weights = {
        term: math.log(1 + (total - df + 0.5) / (df + 0.5))
        for term, df in doc_freq
        if df > 0
    }
    if not weights:
        return []

    # One "+ CASE WHEN chunk contains word THEN idf ELSE 0 END" per word.
    params: dict[str, object] = {"experiment": experiment, "k": k,
                                 "any_term": " | ".join(weights)}
    score_parts = []
    for i, (term, weight) in enumerate(weights.items()):
        params[f"t{i}"], params[f"w{i}"] = term, weight
        score_parts.append(f"CASE WHEN c.content_tsv @@ %(t{i})s::tsquery THEN %(w{i})s ELSE 0 END")

    sql = f"""
        SELECT c.id, d.source_path, d.title, c.section, c.content,
               ({' + '.join(score_parts)})
               + 0.1 * ts_rank_cd(c.content_tsv, %(any_term)s::tsquery, 1) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.experiment = %(experiment)s
          AND c.content_tsv @@ %(any_term)s::tsquery
        ORDER BY score DESC
        LIMIT %(k)s
    """
    return _to_hits(conn.execute(sql, params).fetchall())


# ------------------------------------------------------------------ fusion

def reciprocal_rank_fusion(result_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """score(chunk) = sum over lists of 1 / (k + rank in that list).
    A chunk ranked well by BOTH methods rises to the top. k = 60 is the
    value from the original RRF paper; it stops a single #1 from dominating."""
    scores: dict[int, float] = {}
    first_seen: dict[int, Hit] = {}
    for results in result_lists:
        for rank, hit in enumerate(results, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(hit.chunk_id, hit)
    ordered = sorted(first_seen, key=lambda chunk_id: scores[chunk_id], reverse=True)
    return [replace(first_seen[chunk_id], score=scores[chunk_id]) for chunk_id in ordered]


# ------------------------------------------------------------------ dedupe

def limit_per_document(hits: list[Hit], max_per_doc: int) -> list[Hit]:
    """Keep at most max_per_doc chunks from any one file, so the top results
    show more distinct sources. 0 means no limit."""
    if max_per_doc <= 0:
        return hits
    counts: dict[str, int] = {}
    kept = []
    for hit in hits:
        if counts.get(hit.source_path, 0) < max_per_doc:
            kept.append(hit)
            counts[hit.source_path] = counts.get(hit.source_path, 0) + 1
    return kept


# ------------------------------------------------------- exact-match boost

# Code identifiers: camelCase (backoffLimit), PascalCase with an inner
# capital (CrashLoopBackOff, NoExecute), or dotted names (kubernetes.io/basic-auth).
IDENTIFIER_RE = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b|\b\w+\.\w+[\w./-]*")


def find_identifiers(question: str) -> list[str]:
    return IDENTIFIER_RE.findall(question)


def boost_exact_matches(question: str, hits: list[Hit]) -> list[Hit]:
    """If the question names a code identifier, move chunks that contain it
    word for word ahead of chunks that don't, keeping the reranker's order
    inside each group. The cross-encoder was trained on web questions and
    doesn't treat 'podManagementPolicy' as special; a literal match is
    strong evidence it can miss."""
    identifiers = [i.lower() for i in find_identifiers(question)]
    if not identifiers:
        return hits

    def contains_identifier(hit: Hit) -> bool:
        text = f"{hit.section} {hit.content}".lower()
        return any(identifier in text for identifier in identifiers)

    # sorted() is stable: equal keys keep their original (reranked) order.
    return sorted(hits, key=lambda hit: not contains_identifier(hit))
