"""Checks the fast (numba) outputs against the Python outputs for the same days.

    python -m src.fast.compare --dates 2026-09-01

Compares data/processed_fast with data/processed and data/fills_fast with data/fills.
Prints "identical", or the columns and row counts that differ."""
from __future__ import annotations

import argparse
from datetime import date

import polars as pl

from src.config import DATA_DIR, PROCESSED_DIR


def compare(a_path, b_path, label: str, ignore=()) -> None:
    if not a_path.exists() or not b_path.exists():
        print(f"  {label}: missing {a_path if not a_path.exists() else b_path}")
        return
    a, b = pl.read_parquet(a_path), pl.read_parquet(b_path)
    a, b = a.drop([c for c in ignore if c in a.columns]), b.drop([c for c in ignore if c in b.columns])
    if a.equals(b):
        print(f"  {label}: identical ({a.height:,} rows)")
        return
    if a.shape != b.shape or a.columns != b.columns:
        print(f"  {label}: DIFFERENT shape/columns {a.shape} vs {b.shape}")
        return
    for c in a.columns:
        x, y = a[c], b[c]
        if x.dtype.is_float():
            close = ((x - y).abs() <= 1e-9 * (1 + y.abs())).fill_null(False)
            bad = ~(close | (x.is_null() & y.is_null()) | (x.is_nan() & y.is_nan()).fill_null(False))
        else:
            bad = ~(x.eq_missing(y))
        n = int(bad.fill_null(True).sum())
        if n:
            print(f"  {label}: column {c}: {n:,} of {a.height:,} rows differ")
    print(f"  {label}: done (float columns compared with 1e-9 relative tolerance)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="tardis")
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--ignore", nargs="*", default=[], help="columns to leave out, e.g. valid")
    a = p.parse_args()
    for s in a.dates:
        d = date.fromisoformat(s)
        print(f"{d}:")
        compare(DATA_DIR / "processed_fast" / a.source / f"book_{d}.parquet",
                PROCESSED_DIR / a.source / f"book_{d}.parquet", "book", a.ignore)
        compare(DATA_DIR / "fills_fast" / a.source / f"orders_{d}.parquet",
                DATA_DIR / "fills" / a.source / f"orders_{d}.parquet", "orders", a.ignore)


if __name__ == "__main__":
    main()
