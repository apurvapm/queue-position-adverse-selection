"""Basic book features on the reconstructed event table."""
from __future__ import annotations

import numpy as np
import polars as pl

from src.features.ofi import ofi_expr


def add_book_features(events: pl.DataFrame, trade_window_ms: int = 1000, levels: int = 5) -> pl.DataFrame:
    """Adds mid, spread, queue imbalance, microprice, OFI and rolling trade imbalance."""
    bd, ad = f"bid_depth_{levels}", f"ask_depth_{levels}"
    df = events.with_columns(
        ((pl.col("best_bid") + pl.col("best_ask")) / 2).alias("mid_price"),
        (pl.col("best_ask") - pl.col("best_bid")).alias("spread"),
        ((pl.col("bid_qty") - pl.col("ask_qty")) / (pl.col("bid_qty") + pl.col("ask_qty"))).alias("queue_imbalance"),
        ((pl.col(bd) - pl.col(ad)) / (pl.col(bd) + pl.col(ad))).alias(f"depth_imbalance_{levels}"),
        # microprice: mid weighted toward the thinner side (where the price tends to move)
        ((pl.col("best_bid") * pl.col("ask_qty") + pl.col("best_ask") * pl.col("bid_qty"))
         / (pl.col("bid_qty") + pl.col("ask_qty"))).alias("microprice"),
    )
    if "ofi" not in df.columns:  # exact per-message OFI from the replay when present
        df = df.with_columns(ofi_expr())
    if "buy_volume" in df.columns:
        df = df.with_columns(trade_imbalance(df, trade_window_ms))
    return df


def trade_imbalance(df: pl.DataFrame, window_ms: int = 1000) -> pl.Series:
    """(buy - sell) / (buy + sell) aggressive volume over the trailing window.

    Row i uses rows j <= i with ts_j > ts_i - window_ms, so it never sees later rows in the same millisecond."""
    ts = df["ts"].to_numpy()
    cb = np.concatenate(([0.0], np.cumsum(df["buy_volume"].to_numpy())))
    cs = np.concatenate(([0.0], np.cumsum(df["sell_volume"].to_numpy())))
    i = np.arange(len(ts))
    lo = np.searchsorted(ts, ts - window_ms, side="right")
    b = cb[i + 1] - cb[lo]
    s = cs[i + 1] - cs[lo]
    tot = b + s
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(tot > 0, (b - s) / tot, 0.0)
    return pl.Series("trade_imbalance", out)
