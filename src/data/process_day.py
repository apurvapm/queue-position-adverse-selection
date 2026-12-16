"""Rebuilds the book for whole days, one hour at a time, and writes one feature file per day.

    python -m src.data.process_day --source tardis --dates 2025-11-01
    python -m src.data.process_day --source tardis --all
    python -m src.data.process_day --source hf --dates 2026-12-12 --sample-ms 100

Output: data/processed/{source}/book_YYYY-MM-DD.parquet, one row per --sample-ms bucket
(--sample-ms 0 keeps every update: 10-20M rows per day). The book state carries over between hours,
so memory stays small."""
from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta, timezone

import polars as pl

from src.config import MAX_DEPTH, PROCESSED_DIR, raw_root, table_dir
from src.data.loader import event_time
from src.data.reconstruct import Replayer, annotate_checks_with_trades, attach_trades, print_trade_check, trade_consistency
from src.features.orderbook import add_book_features

HOUR = 3_600_000


def day_ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)


def available_days(source: str) -> list[date]:
    d = table_dir("depth", root=raw_root(source))
    return sorted({date.fromisoformat(p.stem[:10]) for p in d.glob("*.parquet")})


def process_day(d: date, source: str = "tardis", sample_ms: int = 100, max_depth: int = MAX_DEPTH,
                trade_window_ms: int = 1000, resync: bool = True):
    root = raw_root(source)
    start_ms, end_ms = day_ms(d), day_ms(d + timedelta(days=1)) - 1
    t0 = time.time()

    # read only this day's files and the previous day's (the anchoring snapshot may be from before midnight)
    def files(table: str) -> list:
        d_dir = table_dir(table, root=root)
        return [p for p in (d_dir / f"{x:%Y-%m-%d}.parquet" for x in (d - timedelta(days=1), d)) if p.exists()]

    snap_lf = pl.scan_parquet(files("snapshots"))
    snaps = snap_lf.filter(pl.col("timestamp_ms") <= end_ms).collect()
    # keep the anchor (latest at/before the day start, else the first of the day) and later snapshots
    ids = snaps.group_by("last_update_id").agg(pl.col("timestamp_ms").min().alias("t")).sort("t")
    before = ids.filter(pl.col("t") <= start_ms)
    anchor = (before.row(-1, named=True) if before.height else ids.row(0, named=True))["last_update_id"]
    snaps = snaps.filter(pl.col("last_update_id") >= anchor)

    r = Replayer(snaps, start_ms, end_ms, max_depth=max_depth, resync_on_snapshot=resync, sample_ms=sample_ms)
    depth_lf = event_time(pl.scan_parquet(files("depth"))).filter(pl.col("last_update_id") > r.anchor_luid)
    warm_from = min(start_ms, r.stats.snapshot_time_ms)
    h = warm_from - warm_from % HOUR
    while h <= end_ms:
        chunk = (depth_lf.filter((pl.col("timestamp_ms") >= h) & (pl.col("timestamp_ms") < h + HOUR))
                 .select("ts", "timestamp_ms", "side", "price", "quantity", "last_update_id").collect())
        r.feed(chunk)
        print(f"  {datetime.fromtimestamp(h / 1000, tz=timezone.utc):%Y-%m-%d %H:00}  "
              f"{chunk.height:>11,} rows   {r.stats.messages:>11,} messages so far", flush=True)
        h += HOUR
    events, stats = r.finish()

    trades = (event_time(pl.scan_parquet(files("trades")))
              .filter((pl.col("timestamp_ms") >= start_ms - 60_000) & (pl.col("timestamp_ms") <= end_ms + 60_000))
              .select("ts", "timestamp_ms", "price", "quantity", "buyer_maker").sort("ts").collect())
    annotate_checks_with_trades(stats.snapshot_checks, trades)
    trades = trades.drop("timestamp_ms")
    events = add_book_features(attach_trades(events, trades), trade_window_ms=trade_window_ms)
    print_trade_check(trade_consistency(events, trades))

    out = PROCESSED_DIR / source / f"book_{d:%Y-%m-%d}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    events.write_parquet(out)
    print(stats.summary())
    print(f"wrote {events.height:,} rows -> {out}  ({time.time() - t0:,.0f} s)")
    return events, stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["tardis", "hf"], default="tardis")
    p.add_argument("--dates", nargs="*", default=[])
    p.add_argument("--all", action="store_true", help="every day present in the raw folder")
    p.add_argument("--sample-ms", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    p.add_argument("--no-resync", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    days = available_days(a.source) if a.all else [date.fromisoformat(x) for x in a.dates]
    if not days:
        p.error("give --dates or --all")
    for d in days:
        out = PROCESSED_DIR / a.source / f"book_{d:%Y-%m-%d}.parquet"
        if out.exists() and not a.overwrite:
            print(f"{d}: already processed ({out})")
            continue
        missing = [t for t in ("depth", "snapshots", "trades")
                   if not (table_dir(t, root=raw_root(a.source)) / f"{d:%Y-%m-%d}.parquet").exists()]
        if missing:  # not downloaded yet, or still being converted
            print(f"{d}: raw {a.source} data incomplete (missing {', '.join(missing)}), skipping")
            continue
        print(f"{d}:")
        process_day(d, a.source, a.sample_ms, a.max_depth, resync=not a.no_resync)


if __name__ == "__main__":
    main()
