"""Create the pgvector extension, tables and indexes from sql/schema.sql.

Run once from the project root:
    python scripts/init_db.py
"""
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv()
schema = (Path(__file__).resolve().parent.parent / "sql" / "schema.sql").read_text()

with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
    conn.execute(schema)
    version = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()[0]

print(f"Schema ready. pgvector version: {version}")
