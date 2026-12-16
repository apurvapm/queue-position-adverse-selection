"""Lazy loaders for the raw parquet tables (polars, with predicate pushdown)."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from src.config import ASSET, EXCHANGE, RAW_DIR, table_dir


def scan(table: str, exchange: str = EXCHANGE, asset: str = ASSET, root: Path = RAW_DIR) -> pl.LazyFrame:
    d = table_dir(table, exchange, asset, root)
    files = sorted(d.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {d}. Download it first (python -m src.data.download or python -m src.data.tardis).")
    return pl.scan_parquet(files)


def event_time(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Add `ts` (ms): exchange event time when present, otherwise local receive time."""
    cols = lf.collect_schema().names()
    if "exchange_ts" in cols:
        return lf.with_columns(pl.coalesce("exchange_ts", "timestamp_ms").alias("ts"))
    return lf.with_columns(pl.col("timestamp_ms").alias("ts"))
