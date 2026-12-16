"""Descriptive microstructure statistics on the processed 100 ms book tables.

price_impact():   how far the mid moves with, and after, aggressive order flow.
touch_flows():    how liquidity at the best bid/ask leaves: through trades or cancels."""
from __future__ import annotations

import numpy as np
import polars as pl

from src.config import TICK
from src.features.dataset import future_change, trailing_sum


def price_impact(events: pl.DataFrame, window_ms: int = 1_000, after_ms: int = 5_000, n_bins: int = 10,
                 every_ms: int = 1_000) -> pl.DataFrame:
    """Bins net aggressive volume over the last `window_ms` and reports per bin:
      * impact: mid change over the same window (ticks)
      * drift:  mid change over the next `after_ms` (does the move continue or revert?)"""
    ev = events.sort("ts")
    ts = ev["ts"].to_numpy()
    mid = ev["mid_price"].to_numpy()
    signed = trailing_sum(ts, ev["buy_volume"].to_numpy() - ev["sell_volume"].to_numpy(), window_ms)
    past = (mid - mid[np.searchsorted(ts, ts - window_ms, side="right").clip(0, len(ts) - 1)]) / TICK
    fut = future_change(ts, mid, after_ms) / TICK
    df = pl.DataFrame({"ts": ts, "signed_volume": signed, "impact_ticks": past, "drift_ticks": fut})
    df = df.filter((pl.col("ts") // every_ms) != (pl.col("ts") // every_ms).shift(1).fill_null(-1)).drop_nans()
    edges = np.unique(np.quantile(df["signed_volume"].to_numpy(), np.linspace(0, 1, n_bins + 1)[1:-1]))
    df = df.with_columns(pl.Series("bin", np.searchsorted(edges, df["signed_volume"].to_numpy(), side="right")))
    return (df.group_by("bin").agg(
                pl.col("signed_volume").mean().alias("mean_signed_volume"),
                pl.col("impact_ticks").mean(), pl.col("drift_ticks").mean(), pl.len().alias("n"))
              .sort("mean_signed_volume"))


def touch_flows(events: pl.DataFrame) -> pl.DataFrame:
    """Per-row estimate of what happened to the queue at the best bid and ask.

    While the best price stays put: change in queue = additions - executions - cancels,
    so cancels >= max(0, -(change in queue) - executions). This is a lower bound, since additions in the
    same 100 ms hide cancels; exact counts need every update (--sample-ms 0) or order-level data."""
    ev = events.sort("ts")
    return ev.with_columns(
        bid_same=(pl.col("best_bid") == pl.col("best_bid").shift(1)),
        ask_same=(pl.col("best_ask") == pl.col("best_ask").shift(1)),
        d_bid=pl.col("bid_qty") - pl.col("bid_qty").shift(1),
        d_ask=pl.col("ask_qty") - pl.col("ask_qty").shift(1),
    ).with_columns(
        bid_exec=pl.when(pl.col("bid_same")).then(pl.col("sell_volume")),
        ask_exec=pl.when(pl.col("ask_same")).then(pl.col("buy_volume")),
        bid_cancel_lb=pl.when(pl.col("bid_same")).then((-pl.col("d_bid") - pl.col("sell_volume")).clip(lower_bound=0)),
        ask_cancel_lb=pl.when(pl.col("ask_same")).then((-pl.col("d_ask") - pl.col("buy_volume")).clip(lower_bound=0)),
        bid_add_lb=pl.when(pl.col("bid_same")).then((pl.col("d_bid") + pl.col("sell_volume")).clip(lower_bound=0)),
        ask_add_lb=pl.when(pl.col("ask_same")).then((pl.col("d_ask") + pl.col("buy_volume")).clip(lower_bound=0)),
    ).select("ts", "best_bid", "best_ask", "bid_qty", "ask_qty", "queue_imbalance",
             "bid_exec", "ask_exec", "bid_cancel_lb", "ask_cancel_lb", "bid_add_lb", "ask_add_lb")


def touch_flow_summary(flows: pl.DataFrame, every: str = "1h") -> pl.DataFrame:
    """Hourly totals: volume executed vs (at least) cancelled at the touch."""
    return (flows.with_columns(pl.col("ts").cast(pl.Datetime("ms")).alias("time")).sort("time")
            .group_by_dynamic("time", every=every)
            .agg(pl.col("bid_exec").sum(), pl.col("bid_cancel_lb").sum(), pl.col("bid_add_lb").sum(),
                 pl.col("ask_exec").sum(), pl.col("ask_cancel_lb").sum(), pl.col("ask_add_lb").sum())
            .with_columns(
                ((pl.col("bid_cancel_lb") + pl.col("ask_cancel_lb")) /
                 (pl.col("bid_exec") + pl.col("ask_exec"))).alias("cancel_to_exec_ratio")))
