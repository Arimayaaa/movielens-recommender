"""Data layer: slim, typed Parquet copies of MovieLens 32M and a DuckDB connection."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RATINGS = PROCESSED / "ratings.parquet"
MOVIES = PROCESSED / "movies.parquet"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def epoch(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


# Global temporal split. Everything before VAL_START trains the candidate models
# that feed the ranker; the VAL window supplies the ranker's labels. The models are
# then refit on everything before TEST_START and scored on the TEST window.
VAL_START = epoch("2023-04-01")
TEST_START = epoch("2023-07-01")
POSITIVE = 4.0  # a rating of 4 or more counts as "watched and liked"


def build_parquet() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    con.execute(f"""
        COPY (
            SELECT user_id::INTEGER AS u, movie_id::INTEGER AS i,
                   rating_value::FLOAT AS y, CAST("timestamp" AS BIGINT) AS ts
            FROM '{(RAW / "ratings.parquet").as_posix()}'
            ORDER BY ts, u, i
        ) TO '{RATINGS.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    con.execute(f"""
        COPY (
            SELECT movie_id::INTEGER AS i, title, genres,
                   TRY_CAST(regexp_extract(trim(title), '\\((\\d{{4}})\\)$', 1) AS INTEGER) AS year
            FROM '{(RAW / "movies.parquet").as_posix()}'
        ) TO '{MOVIES.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    con.execute(f"CREATE VIEW ratings AS SELECT * FROM '{RATINGS.as_posix()}'")
    con.execute(f"CREATE VIEW movies AS SELECT * FROM '{MOVIES.as_posix()}'")
    return con


if __name__ == "__main__":
    build_parquet()
    con = connect()
    print(con.execute("SELECT count(*), count(DISTINCT u), count(DISTINCT i) FROM ratings").fetchall())
    print(con.execute("SELECT count(*), count(year) FROM movies").fetchall())
