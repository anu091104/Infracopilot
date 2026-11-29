# InfraCopilot

A RAG assistant over Linux, Docker, Kubernetes and Ansible documentation, built in phases so each phase teaches one set of concepts.

**Current phase: 1, the ingestion pipeline** (load, chunk, embed, store).

## Project structure

```
infracopilot/
├── ingest/
│   ├── loaders.py     # Markdown / HTML / PDF / text -> clean Document
│   ├── chunkers.py    # fixed, recursive and markdown-aware chunking (hand-written)
│   ├── embedder.py    # Gemini embeddings: batching, retries, normalisation
│   ├── db.py          # Postgres + pgvector: idempotent upserts, vector search
│   └── pipeline.py    # CLI that runs load -> chunk -> embed -> store
├── scripts/
│   ├── init_db.py     # creates the extension, tables and HNSW index
│   └── search.py      # ask a question against one experiment
├── sql/schema.sql
├── data/raw/          # your source docs (not committed to git)
├── requirements.txt
└── .env.example
```

## Concepts in Phase 1

| Step | Concept | Where |
|------|---------|-------|
| Load | Cleaning real-world formats (front matter, template shortcodes, HTML noise) | `loaders.py` |
| Chunk | Chunk size, overlap, structure-aware splitting, heading paths | `chunkers.py` |
| Embed | Document vs query task types, dimensionality, L2 normalisation, rate-limit backoff | `embedder.py` |
| Store | pgvector, cosine distance, HNSW indexes, idempotency with content hashes | `db.py`, `schema.sql` |
| Context | Contextual chunk headers (title + section added before embedding) | `pipeline.py` |

## Setup (Windows, everything on the D drive)

### 1. Project and virtual environment

```powershell
D:
mkdir D:\projects
cd D:\projects
# put the infracopilot folder here, then:
cd infracopilot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "D:\pip-cache"   # keeps pip's download cache off C:
pip install -r requirements.txt
```

If PowerShell blocks the activate script, run this once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 2. Database (Neon, free tier)

1. Create a project at neon.tech.
2. Copy the connection string (it ends in `?sslmode=require`).
3. Copy `.env.example` to `.env`, then paste the string as `DATABASE_URL`.
4. Run:

```powershell
python scripts/init_db.py
```

### 3. Choose an embedding model

Set `EMBED_PROVIDER` in `.env`:

- `local` (default): `BAAI/bge-base-en-v1.5` runs on your CPU through fastembed. It's free with no limits. The first run downloads about 210 MB into `models_cache/` inside the project.
- `gemini`: Google's embedding API. Needs `GEMINI_API_KEY`. The free tier allows about 100 texts per minute and 1,000 per day.

The provider is added to every experiment label (for example `markdown_512_64_local`), because vectors from different models can't be compared.

### 4. Get the docs (Kubernetes concepts)

```powershell
cd D:\projects
git clone --depth 1 --filter=blob:none --sparse https://github.com/kubernetes/website.git k8s-website
cd k8s-website
git sparse-checkout set content/en/docs/concepts
Copy-Item -Recurse content\en\docs\concepts D:\projects\infracopilot\data\raw\kubernetes
cd D:\projects\infracopilot
```

The Kubernetes docs are licensed CC BY 4.0. Credit them in this README when you publish.

### 5. Check the setup

```powershell
python -m scripts.check_setup
```

It checks the code files, `.env`, packages, documents and database, and tells you what to fix. Run it whenever something breaks.

## Running Phase 1

### Step 1: dry run (free, no API calls)

```powershell
python -m ingest.pipeline --dry-run --strategy fixed --show 3
python -m ingest.pipeline --dry-run --strategy recursive --show 3
python -m ingest.pipeline --dry-run --strategy markdown --show 3
```

Read the sample chunks and the stats. Things to notice:

- `fixed` cuts in the middle of words and sentences.
- `markdown` keeps each chunk inside one section and records its heading path, but it creates more tiny chunks.

### Step 2: small real run

```powershell
python -m ingest.pipeline --strategy markdown --limit 30
```

Run it a second time. Every document should be skipped as unchanged. That is idempotency working.

### Step 3: full runs for your experiments

```powershell
python -m ingest.pipeline --strategy fixed --chunk-size 512 --overlap 64
python -m ingest.pipeline --strategy recursive --chunk-size 512 --overlap 64
python -m ingest.pipeline --strategy markdown --chunk-size 512 --overlap 64
python -m ingest.pipeline --strategy markdown --chunk-size 256 --overlap 32
```

Each run is stored under its own experiment label, so they never overwrite each other.

### Step 4: compare experiments

```powershell
python -m scripts.search "How do I limit the CPU a container can use?" --experiment markdown_512_64_local
python -m scripts.search "How do I limit the CPU a container can use?" --experiment fixed_512_64_local
```

Check what is in the database (run in Neon's SQL editor):

```sql
SELECT experiment, COUNT(*) AS chunks, ROUND(AVG(token_count)) AS avg_tokens
FROM chunks
GROUP BY experiment;
```

## Experiment log (fill this in)

Write 5 questions you know the answers to. For each experiment, count how many questions get the right chunk in the top 3. These questions become the start of your Phase 4 evaluation set.

| Experiment | Chunks | Avg tokens | Right chunk in top 3 (out of 5) | Notes |
|------------|--------|------------|---------------------------------|-------|
| fixed_512_64_local | | | | |
| recursive_512_64_local | | | | |
| markdown_512_64_local | | | | |
| markdown_256_32_local | | | | |

## Stretch tasks (do these yourself)

1. **Merge tiny sections.** In `chunkers.py`, join markdown sections under 50 tokens with the next section. Measure the change in the tiny-chunk percentage.
2. **Exact token counts.** Replace the 4-characters-per-token estimate with the model's real token counter and compare.
3. **Never split code blocks.** Keep ``` blocks whole, even when a chunk grows over the size limit.
4. **Add the Docker docs** (`docker/docs` repo on GitHub) as a second source, and store the source name as metadata.

## What I learned (Phase 1)

-
-
-
