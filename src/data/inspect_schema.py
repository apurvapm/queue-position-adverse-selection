"""Print schema, row counts, time range and snapshot info for downloaded data.

    python -m src.data.inspect_schema
"""
from __future__ import annotations

import polars as pl

from src.config import TABLES
from src.data.loader import scan


def fmt_ms(ms) -> str:
    return "n/a" if ms is None else str(pl.Series([ms]).cast(pl.Datetime("ms"))[0])


def main() -> None:
    for t in TABLES:
        print("=" * 70, f"\n{t}")
        try:
            lf = scan(t)
        except FileNotFoundError as e:
            print(" ", e)
            continue
        print("  schema:")
        for name, dtype in lf.collect_schema().items():
            print(f"    {name:18s} {dtype}")
        s = lf.select(pl.len().alias("rows"), pl.col("timestamp_ms").min().alias("t0"), pl.col("timestamp_ms").max().alias("t1")).collect()
        print(f"  rows: {s['rows'][0]:,}")
        print(f"  time: {fmt_ms(s['t0'][0])}  ->  {fmt_ms(s['t1'][0])}")
        print("  head:")
        print(lf.head(5).collect())
        if t == "snapshots":
            snaps = (lf.group_by("last_update_id").agg(pl.col("timestamp_ms").min(), pl.len().alias("levels"))
                       .sort("timestamp_ms").collect())
            print(f"  snapshots: {snaps.height}")
            print(snaps.with_columns(pl.col("timestamp_ms").cast(pl.Datetime("ms")).alias("time")).head(20))


if __name__ == "__main__":
    main()
