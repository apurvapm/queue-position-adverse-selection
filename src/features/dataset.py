"""Turns processed book files (100 ms rows) into a modelling dataset: features + future price-move labels.

Features, known at time t from rows at or before t:
  ofi_{w}       order-flow imbalance over the trailing window w / typical touch size (past-hour median, see touch_scale)
  queue_imb     (bid_qty - ask_qty) / (bid_qty + ask_qty) at the touch
  depth_imb_5   the same over the top 5 levels
  trade_imb_{w} (buy - sell) / (buy + sell) aggressive volume over the trailing window w
  micro_dev     microprice - mid, in ticks
  spread_ticks  spread in ticks

Labels, from the future only:
  dmid_{h}      mid(t + h) - mid(t) in ticks (last book state at or before t + h)
  dir_{h}       sign of dmid_{h}

Rows whose horizon runs past the end of the day get null labels and are dropped."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.config import PROCESSED_DIR, TICK

WINDOWS_MS = (1_000, 5_000)
HORIZONS_MS = (1_000, 5_000, 30_000)
# micro_dev stays out of the models: with a one-tick spread it equals 0.5 * queue_imb exactly
FEATURES = ("ofi_1s", "ofi_5s", "queue_imb", "depth_imb_5", "trade_imb_1s", "trade_imb_5s", "spread_ticks")


def _name(ms: int) -> str:
    return f"{ms // 1000}s" if ms % 1000 == 0 else f"{ms}ms"


def trailing_sum(ts: np.ndarray, x: np.ndarray, window_ms: int) -> np.ndarray:
    """Sum of x over rows j <= i with ts_j > ts_i - window_ms (causal)."""
    c = np.concatenate(([0.0], np.cumsum(x)))
    i = np.arange(len(ts))
    lo = np.searchsorted(ts, ts - window_ms, side="right")
    return c[i + 1] - c[lo]


def future_change(ts: np.ndarray, x: np.ndarray, horizon_ms: int) -> np.ndarray:
    """x(t + h) - x(t), with x(t + h) = value at the last row with ts <= t + h. NaN past the end."""
    j = np.searchsorted(ts, ts + horizon_ms, side="right") - 1
    out = x[j] - x
    out[ts + horizon_ms > ts[-1]] = np.nan
    return out


SCALE_WINDOW_S = 3_600


def touch_scale(ts: np.ndarray, touch: np.ndarray, window_s: int = SCALE_WINDOW_S) -> np.ndarray:
    """Typical one-side touch size per row, from the past only.

    The touch size is sampled once per second; row i gets the median of the samples in the trailing
    `window_s` up to the end of the previous second (an expanding median during the first window).
    A median keeps rare large walls from dragging the scale up."""
    sec = ts // 1000
    last = np.r_[sec[1:] != sec[:-1], True]                 # last row of each second
    s_sec, s_val = sec[last], touch[last]
    n = len(s_sec)
    med = np.empty(n)
    # one sample per second that has rows
    lo = np.searchsorted(s_sec, s_sec - window_s, side="right")
    first_full = np.searchsorted(lo, 1)                      # before this, the window starts at sample 0
    for k in range(min(first_full, n)):                      # expanding median during the first window
        med[k] = np.median(s_val[: k + 1])
    if first_full < n:
        med[first_full:] = _rolling_median_by_index(s_val, lo, first_full)
    # row i -> median as of the previous second (samples with s_sec < sec_i)
    j = np.searchsorted(s_sec, sec, side="left") - 1
    out = np.where(j >= 0, med[np.maximum(j, 0)], touch)
    return np.where(out > 0, out, 1.0)


def _rolling_median_by_index(vals: np.ndarray, lo: np.ndarray, start: int) -> np.ndarray:
    """median(vals[lo[k] : k + 1]) for k >= start, via a sorted window (O(n log w))."""
    from bisect import insort, bisect_left
    window = sorted(vals[lo[start]: start].tolist())
    out = np.empty(len(vals) - start)
    left = lo[start]
    for k in range(start, len(vals)):
        insort(window, vals[k])
        while left < lo[k]:
            del window[bisect_left(window, vals[left])]
            left += 1
        m = len(window)
        out[k - start] = window[m // 2] if m % 2 else 0.5 * (window[m // 2 - 1] + window[m // 2])
    return out


def build_day(events: pl.DataFrame, windows_ms=WINDOWS_MS, horizons_ms=HORIZONS_MS,
              day_median_scale: bool = False) -> pl.DataFrame:
    """day_median_scale=True uses the whole day's median touch size (looks ahead); kept only for comparison."""
    ev = events.sort("ts")
    ts = ev["ts"].to_numpy()
    mid = ev["mid_price"].to_numpy()
    half = ((ev["bid_qty"] + ev["ask_qty"]) / 2).to_numpy()
    touch = (np.median(half) or 1.0) if day_median_scale else touch_scale(ts, half)
    ofi = ev["ofi"].to_numpy() / touch
    buy = ev["buy_volume"].to_numpy()
    sell = ev["sell_volume"].to_numpy()
    cols = {
        "ts": ts,
        "mid_price": mid,
        "queue_imb": ev["queue_imbalance"].to_numpy(),
        "depth_imb_5": ev["depth_imbalance_5"].to_numpy(),
        "micro_dev": (ev["microprice"] - ev["mid_price"]).to_numpy() / TICK,
        "spread_ticks": ev["spread"].to_numpy() / TICK,
    }
    for w in windows_ms:
        cols[f"ofi_{_name(w)}"] = trailing_sum(ts, ofi, w)
        b, s = trailing_sum(ts, buy, w), trailing_sum(ts, sell, w)
        with np.errstate(invalid="ignore", divide="ignore"):
            cols[f"trade_imb_{_name(w)}"] = np.where(b + s > 0, (b - s) / (b + s), 0.0)
        cols[f"signed_vol_{_name(w)}"] = b - s
    for h in horizons_ms:
        d = future_change(ts, mid, h) / TICK
        cols[f"dmid_{_name(h)}"] = d
        cols[f"dir_{_name(h)}"] = np.sign(d)
    return pl.DataFrame(cols).with_columns(pl.col("^(dmid|dir)_.*$").fill_nan(None))


def processed_days(source: str = "tardis", root: Path = PROCESSED_DIR) -> list[date]:
    return sorted(date.fromisoformat(p.stem.removeprefix("book_")) for p in (root / source).glob("book_????-??-??.parquet"))


def load_dataset(source: str = "tardis", days: list[date] | None = None, every_ms: int = 1_000,
                 root: Path = PROCESSED_DIR, day_median_scale: bool = False) -> pl.DataFrame:
    """Features + labels for many days, one row every `every_ms` (default 1 s).

    1 s sampling keeps neighbouring rows from being near-duplicates, which would overstate certainty."""
    days = days or processed_days(source, root)
    parts = []
    for d in days:
        ev = pl.read_parquet(root / source / f"book_{d:%Y-%m-%d}.parquet")
        ds = build_day(ev, day_median_scale=day_median_scale)
        if every_ms:
            ds = ds.filter((pl.col("ts") // every_ms) != (pl.col("ts") // every_ms).shift(1).fill_null(-1))
        parts.append(ds.with_columns(pl.lit(d).alias("day")))
    if not parts:
        raise FileNotFoundError(f"No processed days in {root / source}. Run python -m src.data.process_day first.")
    return pl.concat(parts)
