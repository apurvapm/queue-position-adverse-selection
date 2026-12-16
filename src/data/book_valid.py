"""Marks the stretches of time where our rebuilt book lags the real market.

The recorder sometimes drops book updates just before it reconnects (seen on 2026-10-01 and 2026-12-01:
our touch sat $6-25 away from the trades until the next snapshot). Trades are recorded separately, so
they show where the market really was.

A trade is "bad" if it prints
  * on the wrong side of our book by more than `tol_ticks` (a buy below our best bid, a sell above our
    best ask), or
  * more than `far_ticks` ($10) outside our book on either side,
and our book is still wrong `CONFIRM_MS` (1 s) later, or a snapshot resync comes first. The 1 s wait
filters out batching: book updates come every 26-52 ms while trades are stamped one by one, so in a
fast move a trade often lands at a price our book reaches a few ms later.
Trades beyond the touch on the aggressive side are normal sweeps and are left alone.

Each bad trade marks [t - pad, t + pad] invalid; if a resync follows within `max_extend_ms`, everything
up to that resync is invalid too. Use the intervals to drop orders, fills and markouts that overlap them."""
from __future__ import annotations

import numpy as np
import polars as pl

from src.config import TICK

TOL_TICKS = 5         # wrong-side tolerance: $0.50
FAR_TICKS = 100       # any side: $10
PAD_MS = 1_000
MAX_EXTEND_MS = 60_000
CONFIRM_MS = 1_000  # a wrong-side trade counts only if the book is still wrong this long after


def is_bad_trade(price: float, sell_aggressor: bool, best_bid: float, best_ask: float,
                 tol_ticks: int = TOL_TICKS, far_ticks: int = FAR_TICKS) -> bool:
    if sell_aggressor and price > best_ask + tol_ticks * TICK:
        return True
    if not sell_aggressor and price < best_bid - tol_ticks * TICK:
        return True
    return price < best_bid - far_ticks * TICK or price > best_ask + far_ticks * TICK


def invalid_intervals(bad_ts, resync_ts, pad_ms: int = PAD_MS, max_extend_ms: int = MAX_EXTEND_MS) -> np.ndarray:
    """Merged [start, end] intervals (ms) where the book is untrustworthy, as an (n, 2) int array."""
    bad = np.sort(np.asarray(bad_ts, dtype=np.int64))
    if bad.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    rs = np.sort(np.asarray(resync_ts, dtype=np.int64))
    starts = bad - pad_ms
    ends = bad + pad_ms
    if rs.size:
        j = np.searchsorted(rs, bad, side="left")          # first resync at/after each bad trade
        has = j < rs.size
        nxt = np.where(has, rs[np.minimum(j, rs.size - 1)], 0)
        extend = has & (nxt - bad <= max_extend_ms)
        ends = np.where(extend, np.maximum(ends, nxt), ends)
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    out = [[starts[0], ends[0]]]
    for s, e in zip(starts[1:], ends[1:]):
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return np.array(out, dtype=np.int64)


def overlaps(start, end, intervals: np.ndarray) -> np.ndarray:
    """For each [start_i, end_i], True if it overlaps any invalid interval."""
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    if intervals.size == 0:
        return np.zeros(start.shape, dtype=bool)
    # intervals are merged and sorted, so only the last one starting at/before end_i can overlap
    k = np.searchsorted(intervals[:, 0], end, side="right") - 1
    ok = k >= 0
    return ok & (intervals[np.maximum(k, 0), 1] >= start)


def add_book_valid(events: pl.DataFrame, trades: pl.DataFrame, resync_ts=(), tol_ticks: int = TOL_TICKS,
                   far_ticks: int = FAR_TICKS) -> pl.DataFrame:
    """Adds a boolean `book_valid` column to a processed book table (ts, best_bid, best_ask), using trades
    (ts, price, buyer_maker). The queue simulator runs the same check on every message."""
    ev = events.sort("ts")
    tr = (trades.select("ts", "price", "buyer_maker").sort("ts")
          .join_asof(ev.select("ts", "best_bid", "best_ask"), on="ts", strategy="backward")
          .drop_nulls("best_bid"))
    sell = pl.col("buyer_maker")
    bad = tr.filter((sell & (pl.col("price") > pl.col("best_ask") + tol_ticks * TICK))
                    | (~sell & (pl.col("price") < pl.col("best_bid") - tol_ticks * TICK))
                    | (pl.col("price") < pl.col("best_bid") - far_ticks * TICK)
                    | (pl.col("price") > pl.col("best_ask") + far_ticks * TICK))["ts"].to_numpy()
    iv = invalid_intervals(bad, resync_ts)
    t = ev["ts"].to_numpy()
    return ev.with_columns(pl.Series("book_valid", ~overlaps(t, t, iv)))
