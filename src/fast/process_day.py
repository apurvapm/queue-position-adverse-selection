"""Fast (numba) version of src.data.process_day: same output, same columns.

    python -m src.fast.process_day --source tardis --dates 2026-09-01
    python -m src.fast.process_day --source tardis --all --out data/processed

Writes to data/processed_fast/{source}/ unless --out is given (src.fast.compare checks the two match)."""
from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from src.config import DATA_DIR, MAX_DEPTH, raw_root, table_dir
from src.data.loader import event_time
from src.data.process_day import HOUR, available_days, day_ms
from src.data.reconstruct import annotate_checks_with_trades, attach_trades, print_trade_check, trade_consistency
from src.fast import kernels as K
from src.fast.replay import FastReplayer
from src.features.orderbook import add_book_features

FAST_PROCESSED = DATA_DIR / "processed_fast"


def day_inputs(d: date, source: str):
    """Snapshots (anchor + later), a lazy depth scan and the day's trades, exactly as process_day reads them."""
    root = raw_root(source)
    start_ms, end_ms = day_ms(d), day_ms(d + timedelta(days=1)) - 1

    def files(table: str) -> list:
        dd = table_dir(table, root=root)
        return [p for p in (dd / f"{x:%Y-%m-%d}.parquet" for x in (d - timedelta(days=1), d)) if p.exists()]

    snaps = pl.scan_parquet(files("snapshots")).filter(pl.col("timestamp_ms") <= end_ms).collect()
    ids = snaps.group_by("last_update_id").agg(pl.col("timestamp_ms").min().alias("t")).sort("t")
    before = ids.filter(pl.col("t") <= start_ms)
    anchor = (before.row(-1, named=True) if before.height else ids.row(0, named=True))["last_update_id"]
    snaps = snaps.filter(pl.col("last_update_id") >= anchor)
    depth_lf = event_time(pl.scan_parquet(files("depth")))
    trades = (event_time(pl.scan_parquet(files("trades")))
              .filter((pl.col("timestamp_ms") >= start_ms - 60_000) & (pl.col("timestamp_ms") <= end_ms + 60_000))
              .select("ts", "timestamp_ms", "price", "quantity", "buyer_maker").collect())
    return start_ms, end_ms, snaps, depth_lf, trades


def replay_day(r: FastReplayer, depth_lf: pl.LazyFrame, start_ms: int, end_ms: int, verbose: bool = True) -> None:
    depth_lf = depth_lf.filter(pl.col("last_update_id") > r.anchor_luid)
    warm_from = min(start_ms, r.stats.snapshot_time_ms)
    h = warm_from - warm_from % HOUR
    while h <= end_ms:
        t0 = time.time()
        chunk = (depth_lf.filter((pl.col("timestamp_ms") >= h) & (pl.col("timestamp_ms") < h + HOUR))
                 .select("ts", "timestamp_ms", "side", "price", "quantity", "last_update_id").collect())
        t1 = time.time()
        r.feed(chunk)
        if verbose:
            print(f"  {datetime.fromtimestamp(h / 1000, tz=timezone.utc):%Y-%m-%d %H:00}  "
                  f"{chunk.height:>11,} rows   {int(r.S[K.MESSAGES]):>11,} messages so far   "
                  f"(read {t1 - t0:,.1f} s, replay {time.time() - t1:,.1f} s)", flush=True)
        h += HOUR


def process_day(d: date, source: str = "tardis", sample_ms: int = 100, max_depth: int = MAX_DEPTH,
                trade_window_ms: int = 1000, resync: bool = True, out_dir: Path = FAST_PROCESSED):
    t0 = time.time()
    start_ms, end_ms, snaps, depth_lf, trades = day_inputs(d, source)
    trades = trades.sort("ts")
    r = FastReplayer(snaps, start_ms, end_ms, max_depth=max_depth, resync_on_snapshot=resync, sample_ms=sample_ms)
    replay_day(r, depth_lf, start_ms, end_ms)
    events, stats = r.finish()
    annotate_checks_with_trades(stats.snapshot_checks, trades)
    trades = trades.drop("timestamp_ms")
    events = add_book_features(attach_trades(events, trades), trade_window_ms=trade_window_ms)
    print_trade_check(trade_consistency(events, trades))
    out = out_dir / source / f"book_{d:%Y-%m-%d}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    events.write_parquet(out)
    print(stats.summary())
    print(f"wrote {events.height:,} rows -> {out}  ({time.time() - t0:,.0f} s)")
    return events, stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["tardis", "hf"], default="tardis")
    p.add_argument("--dates", nargs="*", default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--sample-ms", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    p.add_argument("--no-resync", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", type=Path, default=FAST_PROCESSED, help="output folder (default data/processed_fast)")
    a = p.parse_args()
    days = available_days(a.source) if a.all else [date.fromisoformat(x) for x in a.dates]
    if not days:
        p.error("give --dates or --all")
    for d in days:
        out = a.out / a.source / f"book_{d:%Y-%m-%d}.parquet"
        if out.exists() and not a.overwrite:
            print(f"{d}: already processed ({out})")
            continue
        missing = [t for t in ("depth", "snapshots", "trades")
                   if not (table_dir(t, root=raw_root(a.source)) / f"{d:%Y-%m-%d}.parquet").exists()]
        if missing:
            print(f"{d}: raw {a.source} data incomplete (missing {', '.join(missing)}), skipping")
            continue
        print(f"{d}:")
        process_day(d, a.source, a.sample_ms, a.max_depth, resync=not a.no_resync, out_dir=a.out)


if __name__ == "__main__":
    main()
