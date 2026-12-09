"""Ask one question and see what each search mode returns.

Examples (run from the project root):
    python -m scripts.search "What does backoffLimit do?" --experiment markdown_512_64_local
    python -m scripts.search "What does backoffLimit do?" --experiment markdown_512_64_local --mode keyword
    python -m scripts.search "How do I run a task every night?" --experiment markdown_512_64_local --mode all --brief

Modes: vector, keyword, hybrid, rerank (default), or all.
"""
import argparse

from dotenv import load_dotenv

from ingest.embedder import get_provider
from retrieval.methods import limit_per_document
from retrieval.retriever import MODES, Retriever


def print_hits(hits, k: int, brief: bool) -> None:
    if not hits:
        print("  (no results)")
    for rank, hit in enumerate(hits[:k], start=1):
        print(f"#{rank}  score={hit.score:.3f}  {hit.source_path}  [{hit.section or '-'}]")
        if not brief:
            text = hit.content[:400] + ("..." if len(hit.content) > 400 else "")
            print(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--mode", default="rerank", choices=[*MODES, "all"])
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--max-per-doc", type=int, default=2,
                        help="max chunks shown from one file (0 = no limit)")
    parser.add_argument("--brief", action="store_true", help="only show rank lines")
    args = parser.parse_args()

    load_dotenv()
    provider = get_provider()
    if not args.experiment.endswith(f"_{provider}"):
        print(f"Warning: EMBED_PROVIDER is '{provider}' but experiment '{args.experiment}' "
              f"may have been embedded with another model.\n")

    modes = MODES if args.mode == "all" else (args.mode,)
    retriever = Retriever()
    results = retriever.search_modes(args.question, args.experiment, modes)
    retriever.close()

    for mode in modes:
        print(f"\n=== {mode} ===")
        print_hits(limit_per_document(results[mode], args.max_per_doc), args.k, args.brief)
    print("\nScores are not comparable across modes: each mode scores differently. Compare ranks.")


if __name__ == "__main__":
    main()
