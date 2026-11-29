"""Run the ingestion pipeline: load -> chunk -> embed -> store.

Examples (run from the project root):
    python -m ingest.pipeline --dry-run --show 3
    python -m ingest.pipeline --strategy markdown --chunk-size 512 --overlap 64
    python -m ingest.pipeline --strategy fixed --limit 20
"""
from __future__ import annotations

import argparse
import statistics

from dotenv import load_dotenv

from .chunkers import STRATEGIES, Chunk, chunk_text
from .loaders import Document, load_directory


def embedding_input(doc: Document, chunk: Chunk) -> str:
    """Contextual chunk header: prepend the document title and heading path
    before embedding, so a chunk like "Set it to 3" still carries what
    "it" refers to. The stored content stays clean."""
    header = doc.title if not chunk.section else f"{doc.title} > {chunk.section}"
    return f"{header}\n\n{chunk.text}"


def print_stats(all_chunks: list[Chunk], doc_count: int) -> None:
    if not all_chunks:
        print("No chunks produced.")
        return
    sizes = [c.token_count for c in all_chunks]
    small = sum(1 for s in sizes if s < 50)
    print("\n=== Chunk stats ===")
    print(f"documents       : {doc_count}")
    print(f"chunks          : {len(sizes)}")
    print(f"tokens avg/med  : {statistics.mean(sizes):.0f} / {statistics.median(sizes):.0f}")
    print(f"tokens min/max  : {min(sizes)} / {max(sizes)}")
    print(f"tiny (<50 tok)  : {small} ({small / len(sizes):.0%})")


def main() -> None:
    parser = argparse.ArgumentParser(description="InfraCopilot ingestion pipeline")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--strategy", choices=STRATEGIES, default="markdown")
    parser.add_argument("--chunk-size", type=int, default=512, help="in tokens")
    parser.add_argument("--overlap", type=int, default=64, help="in tokens")
    parser.add_argument("--experiment", help="label stored with chunks; default strategy_size_overlap")
    parser.add_argument("--limit", type=int, help="only process the first N documents")
    parser.add_argument("--dry-run", action="store_true", help="chunk only; no API calls, no DB")
    parser.add_argument("--show", type=int, default=0, help="print N sample chunks")
    args = parser.parse_args()

    load_dotenv()
    from .embedder import get_provider

    # The provider is part of the label: vectors from different models live
    # in different "spaces" and must never be mixed or compared.
    provider = get_provider()
    experiment = args.experiment or f"{args.strategy}_{args.chunk_size}_{args.overlap}_{provider}"
    print(f"Experiment: {experiment}  (dry run: {args.dry_run})")

    database = embedder = None
    if not args.dry_run:
        from . import db
        from .embedder import get_embedder

        # Load the model first (slow on the first run), and only then touch
        # the database, so no connection sits idle during the download.
        embedder = get_embedder()
        database = db.Database()

    all_chunks: list[Chunk] = []
    samples: list[tuple[Document, Chunk]] = []
    doc_count = skipped = 0

    for doc in load_directory(args.data_dir):
        if args.limit and doc_count >= args.limit:
            break
        doc_count += 1
        chunks = chunk_text(doc.text, args.strategy, args.chunk_size, args.overlap)
        all_chunks.extend(chunks)
        if len(samples) < args.show and chunks:
            samples.append((doc, chunks[len(chunks) // 2]))

        if args.dry_run or not chunks:
            continue

        # 1. Quick read: already done? (transaction closes right after)
        if database.run(db.is_up_to_date, doc, experiment):
            skipped += 1
            continue

        # 2. Slow work with no database transaction open.
        vectors = embedder.embed_documents([embedding_input(doc, c) for c in chunks])

        # 3. One short write transaction per document; retried on disconnect.
        database.run(db.write_document, doc, experiment, chunks, vectors)
        print(f"  + {doc.source_path}: {len(chunks)} chunks")

    for doc, chunk in samples:
        print(f"\n--- sample: {doc.source_path} | section: {chunk.section or '-'} "
              f"| ~{chunk.token_count} tokens ---")
        print(chunk.text[:800] + ("..." if len(chunk.text) > 800 else ""))

    print_stats(all_chunks, doc_count)
    if not args.dry_run:
        print(f"skipped (unchanged): {skipped}")
        database.close()


if __name__ == "__main__":
    main()
