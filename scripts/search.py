"""Ask one question against one chunking experiment and see what comes back.
This is how you compare experiments by eye in Phase 1.

Examples (run from the project root):
    python -m scripts.search "How do I restart a pod?" --experiment markdown_512_64_local
    python -m scripts.search "What is a DaemonSet?" --experiment fixed_512_64_local -k 3
"""
import argparse

from dotenv import load_dotenv

from ingest import db
from ingest.embedder import get_embedder, get_provider


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    load_dotenv()
    provider = get_provider()
    if not args.experiment.endswith(f"_{provider}"):
        print(f"Warning: EMBED_PROVIDER is '{provider}' but experiment '{args.experiment}' "
              f"may have been embedded with another model. Results will be meaningless.\n")

    query_vector = get_embedder().embed_query(args.question)
    with db.connect() as conn:
        results = db.search(conn, query_vector, args.experiment, args.k)

    if not results:
        print("No results. Check the experiment name (SELECT DISTINCT experiment FROM chunks).")
    for rank, (source, section, content, similarity) in enumerate(results, start=1):
        print(f"\n#{rank}  similarity={similarity:.3f}  {source}  [{section or '-'}]")
        print(content[:500] + ("..." if len(content) > 500 else ""))


if __name__ == "__main__":
    main()
