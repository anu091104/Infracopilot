-- Phase 2: keyword (full-text) search.
--
-- 1. normalize_for_search() prepares technical text for word matching.
--    Postgres's parser treats ".spec.podManagementPolicy" as ONE token (it
--    looks like a hostname), so a search for "podManagementPolicy" would
--    never match it. We therefore:
--      a) turn . / : _ = - into spaces:  spec podManagementPolicy
--      b) also add a camelCase-split copy:  pod Management Policy
--    so both "podManagementPolicy" and "pod management policy" match.
--
-- 2. content_tsv is a "generated column": Postgres computes it from the
--    section heading and chunk text and keeps it up to date by itself.
--    to_tsvector('english', ...) lowercases words, drops stop words
--    ("the", "is") and reduces words to their stem ("running" -> "run").
--
-- 3. The GIN index is an inverted index: for every word it stores which
--    chunks contain it, the same idea search engines use.
--
-- Adding the column rewrites the table once (may take a minute).
-- Safe to run more than once.

CREATE OR REPLACE FUNCTION normalize_for_search(input text)
RETURNS text
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    WITH cleaned AS (
        SELECT regexp_replace(coalesce(input, ''), '[./:_=-]+', ' ', 'g') AS text
    )
    SELECT text || ' ' || regexp_replace(text, '([a-z0-9])([A-Z])', '\1 \2', 'g')
    FROM cleaned
$$;

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS content_tsv tsvector
    GENERATED ALWAYS AS (
        to_tsvector('english', normalize_for_search(coalesce(section, '') || ' ' || content))
    ) STORED;

CREATE INDEX IF NOT EXISTS chunks_content_tsv_gin
    ON chunks USING gin (content_tsv);
