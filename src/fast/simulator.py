"""Fast (numba) version of src.fills.simulator: same orders table, same columns.

    python -m src.fast.simulator --source tardis --all --out data/fills
    python -m src.fast.simulator --source tardis --dates 2025-01-01 --entry-ms 1 --fracs 0 0.1 0.25 0.5 1 --chunk-hours 1

--fracs tests queue positions: one order per side per position, starting with that share of the level
ahead (0 = front), column `frac`. Without --out it writes to data/fills_fast/{source}/."""
from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import polars as pl

from src.config import DATA_DIR, MAX_DEPTH, raw_root, table_dir
from src.data.process_day import available_days
from src.fast.process_day import day_inputs, replay_day
from src.fast.replay import FastQueueSim, FastReplayer
from src.data.book_valid import CONFIRM_MS
from src.fills.simulator import summary

FAST_FILLS = DATA_DIR / "fills_fast"


def simulate_day(d: date, source: str = "tardis", entry_ms: int = 1_000, horizon_ms: int = 60_000,
                 size: float = 0.001, max_depth: int = MAX_DEPTH, verbose: bool = True,
                 fracs: tuple[float, ...] | None = None, chunk_hours: int | None = None) -> pl.DataFrame:
    """entry_ms = 1 places orders at every book update. chunk_hours places orders a few hours at a time
    (one replay per chunk) so millions of orders fit in memory."""
    t0 = time.time()
    start_ms, end_ms, snaps, depth_lf, trades = day_inputs(d, source)
    last = end_ms - horizon_ms
    step = (chunk_hours or 24) * 3_600_000
    parts, invalid_ms = [], 0
    per = len(fracs) if fracs else 1
    for w0 in range(start_ms, last + 1, step):
        w1 = min(w0 + step - 1, last)
        n_upd = (depth_lf.filter((pl.col("timestamp_ms") >= w0) & (pl.col("timestamp_ms") <= w1))
                 .select(pl.col("last_update_id").n_unique()).collect().item())
        max_orders = (min(n_upd, (w1 - w0) // entry_ms + 2) + 16) * 2 * per
        r = FastReplayer(snaps, start_ms, min(w1 + horizon_ms, end_ms), max_depth=max_depth,
                         resync_on_snapshot=True, sample_ms=1_000)
        r.sim = FastQueueSim(trades.drop("timestamp_ms"), w0, w1, entry_ms, horizon_ms, size,
                             max_orders=max_orders, fracs=fracs)
        replay_day(r, depth_lf, start_ms, min(w1 + horizon_ms, end_ms), verbose=verbose and chunk_hours is None)
        r.finish()
        o = r.sim.finish()
        if parts:
            o = o.with_columns(pl.col("oid") + sum(p.height for p in parts))
        parts.append(o)
        invalid_ms = r.sim.invalid_ms if chunk_hours is None else invalid_ms + r.sim.invalid_ms
        if verbose:
            if chunk_hours:
                print(f"  {pl.from_epoch(pl.Series([w0]), time_unit='ms')[0]:%H:%M}-"
                      f"{pl.from_epoch(pl.Series([w1]), time_unit='ms')[0]:%H:%M}: {o.height:,} orders "
                      f"({time.time() - t0:,.0f} s so far)", flush=True)
            else:
                print(f"  stale-book check: {r.sim.n_candidates:,} wrong-side trades, {len(r.sim.bad_trades):,} not caught up "
                      f"within {CONFIRM_MS / 1000:g} s, {len(r.sim.resyncs)} resyncs, "
                      f"{r.sim.invalid_ms / 1000:,.0f} s of the day marked invalid")
    orders = pl.concat(parts).with_columns(pl.lit(d).alias("day"))
    if verbose:
        print(summary(orders if not fracs else orders.filter(pl.col("frac") == max(fracs))))
        print(f"  ({time.time() - t0:,.0f} s)")
    return orders


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["tardis", "hf"], default="tardis")
    p.add_argument("--dates", nargs="*", default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--entry-ms", type=int, default=1_000, help="1 = at every book update")
    p.add_argument("--horizon-s", type=int, default=60)
    p.add_argument("--size", type=float, default=0.001)
    p.add_argument("--fracs", nargs="+", type=float, default=None,
                   help="queue positions to test (share of the level ahead at entry, 0 = front, 1 = back): "
                        "one order per side per position, every entry. Default: one order at the back")
    p.add_argument("--chunk-hours", type=int, default=None,
                   help="place orders this many hours at a time (needed with --entry-ms 1 to fit in memory)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", type=Path, default=FAST_FILLS, help="output folder (default data/fills_fast)")
    a = p.parse_args()
    days = available_days(a.source) if a.all else [date.fromisoformat(x) for x in a.dates]
    if not days:
        p.error("give --dates or --all")
    for d in days:
        out = a.out / a.source / f"orders_{d:%Y-%m-%d}.parquet"
        if out.exists() and not a.overwrite:
            print(f"{d}: already simulated ({out})")
            continue
        missing = [t for t in ("depth", "snapshots", "trades")
                   if not (table_dir(t, root=raw_root(a.source)) / f"{d:%Y-%m-%d}.parquet").exists()]
        if missing:
            print(f"{d}: raw data incomplete (missing {', '.join(missing)}), skipping")
            continue
        print(f"{d}:")
        orders = simulate_day(d, a.source, a.entry_ms, a.horizon_s * 1000, a.size, fracs=a.fracs,
                              chunk_hours=a.chunk_hours)
        out.parent.mkdir(parents=True, exist_ok=True)
        orders.write_parquet(out)
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
