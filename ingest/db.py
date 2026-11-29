"""PostgreSQL + pgvector access.

Concepts:
- content_hash makes ingestion idempotent: re-running the pipeline skips
  files that have not changed instead of embedding them again.
- Keep transactions short. Slow work (embedding) happens with no
  transaction open; the write is one quick transaction per document.
- Hosted databases drop idle connections (Neon also sleeps after a few
  idle minutes). TCP keepalives plus reconnect-and-retry handle that.
  Retrying is safe because every write is idempotent.
- <=> is pgvector's cosine-distance operator; 1 - distance = similarity.
- HNSW is approximate. With a WHERE filter, Postgres may find fewer than
  k matches, so we raise hnsw.ef_search (how many candidates it explores).
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .chunkers import Chunk
from .loaders import Document


def connect() -> psycopg.Connection:
    conn = psycopg.connect(
        os.environ["DATABASE_URL"],
        keepalives=1,
        keepalives_idle=30,
        keepalives_interval=10,
        keepalives_count=5,
        connect_timeout=30,
    )
    register_vector(conn)
    return conn


class Database:
    """Opens a connection when first needed and transparently reconnects
    if the server drops it."""

    def __init__(self, retries: int = 3):
        self.retries = retries
        self.conn: psycopg.Connection | None = None

    def run(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run fn(conn, *args) in one transaction and commit it."""
        for attempt in range(self.retries):
            try:
                if self.conn is None or self.conn.closed:
                    self.conn = connect()
                result = fn(self.conn, *args)
                self.conn.commit()
                return result
            except psycopg.OperationalError as exc:
                self.close()
                if attempt == self.retries - 1:
                    raise
                wait = 3 * (attempt + 1)
                print(f"  ~ database connection lost ({str(exc).strip().splitlines()[0]}); "
                      f"reconnecting in {wait}s")
                time.sleep(wait)

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
        self.conn = None


def is_up_to_date(conn: psycopg.Connection, doc: Document, experiment: str) -> bool:
    """True if this exact file content already has chunks for this experiment."""
    return conn.execute(
        """SELECT EXISTS (
               SELECT 1
               FROM documents d
               JOIN chunks c ON c.document_id = d.id
               WHERE d.source_path = %s
                 AND d.content_hash = %s
                 AND c.experiment = %s
           )""",
        (doc.source_path, doc.content_hash, experiment),
    ).fetchone()[0]


def upsert_document(conn: psycopg.Connection, doc: Document) -> int:
    """Insert or update the document row and return its id. If the file
    content changed, its old chunks (for every experiment) are deleted
    because they are stale."""
    row = conn.execute(
        "SELECT id, content_hash FROM documents WHERE source_path = %s",
        (doc.source_path,),
    ).fetchone()

    if row is None:
        return conn.execute(
            """INSERT INTO documents (source_path, title, doc_type, content_hash)
               VALUES (%s, %s, %s, %s) RETURNING id""",
            (doc.source_path, doc.title, doc.doc_type, doc.content_hash),
        ).fetchone()[0]

    doc_id, old_hash = row
    if old_hash != doc.content_hash:
        conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
        conn.execute(
            """UPDATE documents
               SET title = %s, doc_type = %s, content_hash = %s, ingested_at = now()
               WHERE id = %s""",
            (doc.title, doc.doc_type, doc.content_hash, doc_id),
        )
    return doc_id


def write_document(
    conn: psycopg.Connection,
    doc: Document,
    experiment: str,
    chunks: list[Chunk],
    embeddings: list[np.ndarray],
) -> None:
    """Store one document's chunks. Deleting this experiment's old chunks
    first makes the write idempotent, so a retry can never duplicate rows."""
    doc_id = upsert_document(conn, doc)
    conn.execute(
        "DELETE FROM chunks WHERE document_id = %s AND experiment = %s",
        (doc_id, experiment),
    )
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO chunks
                   (document_id, experiment, chunk_index, section, content, token_count, embedding)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            [
                (doc_id, experiment, c.index, c.section, c.text, c.token_count, emb)
                for c, emb in zip(chunks, embeddings)
            ],
        )


def search(
    conn: psycopg.Connection,
    query_embedding: np.ndarray,
    experiment: str,
    k: int = 5,
) -> list[tuple]:
    conn.execute("SET hnsw.ef_search = 100")
    return conn.execute(
        """SELECT d.source_path, c.section, c.content,
                  1 - (c.embedding <=> %s) AS similarity
           FROM chunks c
           JOIN documents d ON d.id = c.document_id
           WHERE c.experiment = %s
           ORDER BY c.embedding <=> %s
           LIMIT %s""",
        (query_embedding, experiment, query_embedding, k),
    ).fetchall()
