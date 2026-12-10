"""Ask InfraCopilot a question and get a cited answer.

Run from the project root:
    python -m scripts.ask "What does backoffLimit do?"
    python -m scripts.ask                      (interactive: keep asking, empty line to quit)
    python -m scripts.ask "..." --show-sources (also print what the LLM was given)
"""
import argparse

from dotenv import load_dotenv

from generation.answerer import Answer, Answerer
from generation.prompt import source_label


def run_one(answerer: Answerer, question: str, show_sources: bool) -> None:
    answer = Answer(question=question)
    print()
    for piece in answerer.stream(question, answer):
        print(piece, end="", flush=True)
    print("\n")

    if answer.gated:
        print(f"(Refused before calling the LLM: best source scored {answer.top_score:.2f}, "
              f"below MIN_RERANK_SCORE {answerer.min_rerank_score})")
    elif answer.cited_sources:
        print("Sources:")
        for number, hit in answer.cited_sources:
            print(f"  [{number}] {source_label(hit)}")
    if answer.invalid_citations:
        print(f"Warning: cited sources that don't exist: {answer.invalid_citations}")

    if show_sources:
        label = "Sources retrieved (not sent: the gate refused)" if answer.gated else "All sources given to the LLM"
        print(f"\n{label}:")
        for number, hit in enumerate(answer.sources, start=1):
            print(f"  [{number}] score={hit.score:.2f}  {source_label(hit)}")

    t = answer.timings
    parts = [f"retrieval {t.get('retrieval_s', 0):.1f}s"]
    if "first_token_s" in t:
        parts.append(f"first words after {t['first_token_s']:.1f}s")
    parts.append(f"total {t.get('total_s', 0):.1f}s")
    if answer.output_tokens:
        parts.append(f"{answer.prompt_tokens} prompt + {answer.output_tokens} answer tokens")
    print("\n" + " | ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--show-sources", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    answerer = Answerer()
    print(f"InfraCopilot  ({answerer.experiment}, mode {answerer.mode}, "
          f"model {answerer.generator.model})")
    try:
        if args.question:
            run_one(answerer, args.question, args.show_sources)
            return
        while True:
            question = input("\nAsk a question (empty line to quit): ").strip()
            if not question:
                break
            run_one(answerer, question, args.show_sources)
    finally:
        answerer.close()


if __name__ == "__main__":
    main()
