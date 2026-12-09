# Phase 2: Better retrieval, measured

Phase 1 found chunks by meaning only (vector search). Phase 2 adds keyword search, combines the two, reranks the result, and measures every step on 28 test questions.

## The pipeline

```
question --+--> vector search  (top 30) --+
           |                              +--> RRF fusion --> top 20 --> cross-encoder rerank --> top k
           +--> keyword search (top 30) --+
```

## Concepts

| Concept | One-line idea | Where |
|---------|---------------|-------|
| Full-text search | Match the same words, after stemming and dropping stop words | `sql/migrations/002_keyword_search.sql` |
| Inverted index (GIN) | For each word, store which chunks contain it | same file |
| Term normalisation | Split `.spec.podManagementPolicy` into words so exact terms can match | `normalize_for_search()` in the same file |
| IDF (BM25 idea) | Rare words matter more than common ones | `keyword_search()` in `retrieval/methods.py` |
| Reciprocal Rank Fusion | Merge ranked lists using ranks, not scores | `reciprocal_rank_fusion()` |
| Filtered vector search | Make HNSW return enough results when filtering by experiment | `vector_search()` |
| Bi-encoder vs cross-encoder | Fast separate vectors vs slow but accurate pair scoring | `retrieval/reranker.py` |
| Retrieve, then rerank | Cheap wide search first, expensive precise scoring on a few | `retrieval/retriever.py` |
| Evaluation metrics | Hit@k and MRR at the file level | `scripts/evaluate.py` |

## New and changed files

```
retrieval/
├── methods.py      # vector search, keyword search (with IDF), RRF, per-file limit
├── reranker.py     # cross-encoder reranking (fastembed, runs on CPU)
└── retriever.py    # one entry point for the four modes
eval/
└── questions.json  # 28 test questions: 8 conceptual, 10 exact-term, 10 paraphrase
sql/migrations/
└── 002_keyword_search.sql
scripts/
├── evaluate.py     # new: measures every mode
├── search.py       # now has --mode
├── init_db.py      # now also runs sql/migrations/
└── check_setup.py  # now checks Phase 2 too
```

## Running Phase 2

### Step 1: upgrade the database

```powershell
python scripts/init_db.py
python -m scripts.check_setup
```

`init_db` adds the keyword-search column and its index. Postgres fills the column for all your existing chunks, which can take a minute. Nothing needs re-embedding.

### Step 2: compare modes by hand

An exact-term question, where keyword search should shine:

```powershell
python -m scripts.search "What does backoffLimit do?" --experiment markdown_512_64_local --mode all --brief
```

A paraphrased question, where vector search should shine:

```powershell
python -m scripts.search "How do I run a task every night at 2am?" --experiment markdown_512_64_local --mode all --brief
```

The first rerank run downloads the reranker model (about 80 MB) into `models_cache`.

### Step 3: run the evaluation

```powershell
python -m scripts.evaluate
```

By default this evaluates `markdown_512_64_local` and `recursive_512_64_local` across all four modes. To include every experiment:

```powershell
python -m scripts.evaluate --experiments fixed_512_64_local,recursive_512_64_local,markdown_512_64_local,markdown_256_32_local
```

Each run saves a report in `eval/results/` (Markdown plus raw JSON). Commit these. They are the evidence behind your resume numbers.

## How to read the report

- **Hit@3**: share of questions whose right file is in the top 3.
- **MRR@10**: rewards putting the right file higher (1st = 1.0, 2nd = 0.5, 3rd = 0.33).
- **By question type**: expect keyword search to win on exact-term questions, vector search on paraphrased ones, and hybrid to do well on both.
- **Misses**: the questions the best mode still gets wrong. Read them. They tell you what Phase 3 needs to handle.

Scores inside one mode are not comparable with scores from another mode. Compare ranks and metrics.

## Results (fill this in)

Paste the tables from your `eval/results/` report here.

| Experiment | Mode | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|------------|------|-------|-------|-------|--------|
| markdown_512_64_local | vector | | | | |
| markdown_512_64_local | keyword | | | | |
| markdown_512_64_local | hybrid | | | | |
| markdown_512_64_local | rerank | | | | |
| recursive_512_64_local | vector | | | | |
| recursive_512_64_local | keyword | | | | |
| recursive_512_64_local | hybrid | | | | |
| recursive_512_64_local | rerank | | | | |

## Stretch tasks (do these yourself)

1. **Tune fusion.** Change `rrf_k` (60 to 20) and `candidate_k` (30 to 50) in `retriever.py`, re-run the evaluation and record what changes.
2. **Weighted fusion.** Give the vector list more weight than the keyword list in `reciprocal_rank_fusion()`. Does it help paraphrase questions without hurting exact-term ones?
3. **Try a bigger reranker.** Set `RERANK_MODEL=BAAI/bge-reranker-base` in `.env`. Compare quality and the time the evaluation takes.
4. **Add your own questions.** Write 10 more in `eval/questions.json`, especially for topics the current set misses.
5. **Full BM25.** Add term-frequency saturation and length normalisation to `keyword_search()`.

## What I learned (Phase 2)

-
-
-
