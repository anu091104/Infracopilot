"""Check that everything InfraCopilot needs is in place.

Run from the project root:
    python -m scripts.check_setup

Each check prints OK or FAIL with a hint. Fix the first FAIL and run again.
"""
from __future__ import annotations

import os
import py_compile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CODE_FILES = [
    "ingest/loaders.py",
    "ingest/chunkers.py",
    "ingest/embedder.py",
    "ingest/db.py",
    "ingest/pipeline.py",
    "scripts/init_db.py",
    "scripts/search.py",
    "retrieval/methods.py",
    "retrieval/reranker.py",
    "retrieval/retriever.py",
    "scripts/evaluate.py",
    "generation/prompt.py",
    "generation/llm.py",
    "generation/answerer.py",
    "scripts/ask.py",
    "scripts/eval_answers.py",
]
failures = 0


def report(ok: bool, label: str, hint: str = "") -> bool:
    global failures
    print(f"  [{'OK' if ok else 'FAIL'}] {label}" + ("" if ok or not hint else f"\n         -> {hint}"))
    if not ok:
        failures += 1
    return ok


def check_code() -> None:
    print("\n1. Code files")
    for name in CODE_FILES:
        path = ROOT / name
        if not report(path.exists(), name, "file is missing; extract the project zip again"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if text.count("from __future__ import annotations") > 1:
            report(False, f"{name} is not duplicated", "the file contains its code twice; replace it")
            continue
        try:
            py_compile.compile(str(path), doraise=True)
            report(True, f"{name} compiles")
        except py_compile.PyCompileError as exc:
            report(False, f"{name} compiles", str(exc).strip().splitlines()[-1])


def check_env() -> str:
    print("\n2. Settings (.env)")
    report((ROOT / ".env").exists(), ".env exists", "copy .env.example to .env and fill it in")
    load_dotenv(ROOT / ".env")
    report(bool(os.getenv("DATABASE_URL", "").startswith("postgres")), "DATABASE_URL is set",
           "paste your Neon connection string")
    provider = os.getenv("EMBED_PROVIDER", "local").strip().lower()
    report(provider in ("local", "gemini"), f"EMBED_PROVIDER = {provider}", "use local or gemini")
    report(bool(os.getenv("GEMINI_API_KEY")), "GEMINI_API_KEY is set (needed for answers in Phase 3)",
           "create a key in Google AI Studio and add it to .env")
    report(os.getenv("EMBED_DIM", "768") == "768", "EMBED_DIM = 768", "must match vector(768)")
    return provider


def check_packages(provider: str) -> None:
    print("\n3. Packages")
    needed = ["psycopg", "pgvector", "numpy", "dotenv", "pypdf", "bs4"]
    needed += ["fastembed", "google.genai"]
    for module in needed:
        try:
            __import__(module)
            report(True, module)
        except ImportError:
            report(False, module, "run: pip install -r requirements.txt")


def check_data() -> None:
    print("\n4. Documents")
    report((ROOT / "eval" / "questions.json").exists(), "eval/questions.json exists",
           "extract the Phase 2 zip again")
    raw = ROOT / "data" / "raw"
    count = sum(1 for p in raw.rglob("*") if p.suffix.lower() in {".md", ".html", ".pdf", ".txt"})
    report(count > 0, f"{count} document files in data/raw", "download the docs (README step 4)")


def check_database() -> None:
    print("\n5. Database")
    try:
        import psycopg

        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=30) as conn:
            report(True, "can connect")
            has_vector = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
            ).fetchone()[0]
            report(has_vector, "pgvector extension installed", "run: python scripts/init_db.py")
            tables = {row[0] for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
            )}
            report({"documents", "chunks"} <= tables, "tables exist", "run: python scripts/init_db.py")
            has_tsv = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'chunks' AND column_name = 'content_tsv')"
            ).fetchone()[0]
            report(has_tsv, "keyword search column (Phase 2)", "run: python scripts/init_db.py")
            if "chunks" in tables:
                rows = conn.execute(
                    "SELECT experiment, COUNT(*) FROM chunks GROUP BY experiment ORDER BY 1"
                ).fetchall()
                for experiment, n in rows:
                    print(f"         {experiment}: {n} chunks")
    except Exception as exc:
        report(False, "can connect", str(exc).strip().splitlines()[0])


def main() -> None:
    print(f"Checking {ROOT}")
    check_code()
    provider = check_env()
    check_packages(provider)
    check_data()
    check_database()
    print("\nAll good. Run the pipeline." if failures == 0 else f"\n{failures} problem(s) found. Fix the first FAIL.")


if __name__ == "__main__":
    main()
