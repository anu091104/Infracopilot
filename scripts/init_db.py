"""Create or upgrade the database: runs sql/schema.sql, then every file in
sql/migrations/ in name order. Every statement is safe to run again, so
this script is safe to re-run after each phase.

Run from the project root:
    python scripts/init_db.py
"""
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv()
sql_dir = Path(__file__).resolve().parent.parent / "sql"
files = [sql_dir / "schema.sql", *sorted((sql_dir / "migrations").glob("*.sql"))]

with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
    for path in files:
        print(f"Running {path.relative_to(sql_dir.parent)} ...")
        conn.execute(path.read_text())
    version = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()[0]

print(f"Database ready. pgvector version: {version}")
