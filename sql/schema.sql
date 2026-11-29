-- InfraCopilot schema (Phase 1)
-- The vector size (768) must match EMBED_DIM in .env.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per source file.
CREATE TABLE IF NOT EXISTS documents (
    id           SERIAL PRIMARY KEY,
    source_path  TEXT UNIQUE NOT NULL,
    title        TEXT,
    doc_type     TEXT,
    content_hash TEXT NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk. "experiment" lets you keep several chunking
-- strategies side by side (e.g. recursive_512_64 vs markdown_512_64)
-- and compare them on the same questions.
CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    experiment   TEXT NOT NULL,
    chunk_index  INT NOT NULL,
    section      TEXT,
    content      TEXT NOT NULL,
    token_count  INT NOT NULL,
    embedding    vector(768) NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, experiment, chunk_index)
);

-- HNSW = approximate nearest-neighbour index. vector_cosine_ops makes
-- the <=> operator (cosine distance) use it.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_experiment_idx
    ON chunks (experiment);
