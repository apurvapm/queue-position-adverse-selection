"""Why did the number of book messages per hour change between days?

From 2026-08 the Tardis files have about twice as many messages per hour. This compares sample hours:
  * more raw rows and more trades     -> a busier market
  * more raw rows, same trades        -> the feed sends more updates
  * same raw rows, more messages      -> our message splitting is wrong
  * repeated identical messages       -> duplicates in the recording

    python -m src.data.diagnose_rate --dates 2026-06-01 2026-07-01 2026-08-01 2026-09-01
    python -m src.data.diagnose_rate --dates 2026-07-01 2026-08-01 --hours 0 6 12 18"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone

import polars as pl

from src.config import TICK, raw_root, table_dir

HOUR = 3_600_000
FAR_TICKS = 100  # an update more than $10 away from the last trade is "deep in the book"


def hour_stats(depth: pl.DataFrame, trades: pl.DataFrame) -> dict:
    """Statistics for one hour of raw depth rows (and the trades of that hour)."""
    rows = depth.height
    msgs = (depth.group_by("last_update_id")
                 .agg(pl.col("exchange_ts").first(), pl.col("timestamp_ms").first(),
                      pl.len().alias("n"),
                      (pl.col("side") == "bid").any().alias("has_bid"),
                      (pl.col("side") == "ask").any().alias("has_ask"),
                      # order-independent fingerprint of the message content
                      pl.struct("side", "price", "quantity").hash(7).sum().alias("h"))
                 .sort("last_update_id"))
    m = msgs.height
    same_ex_ts = (msgs["exchange_ts"].diff() == 0).sum()
    repeat = (msgs["h"] == msgs["h"].shift(1)).sum()

    # distance of each depth row from the last trade price before it
    far_rows = far_msgs = None
    if trades.height:
        t = trades.select(pl.col("timestamp_ms").alias("t"), pl.col("price").alias("last_px")).sort("t")
        d = (depth.select("timestamp_ms", "last_update_id", "price").sort("timestamp_ms")
                  .join_asof(t, left_on="timestamp_ms", right_on="t", strategy="backward")
                  .drop_nulls("last_px")
                  .with_columns(((pl.col("price") - pl.col("last_px")).abs() / TICK > FAR_TICKS).alias("far")))
        if d.height:
            far_rows = d["far"].mean()
            far_msgs = d.group_by("last_update_id").agg(pl.col("far").all())["far"].mean()
    return {
        "rows": rows, "messages": m, "trades": trades.height,
        "rows_per_msg": rows / m if m else 0,
        "distinct_exchange_ms": msgs["exchange_ts"].n_unique(),
        "msgs_same_exchange_ms_as_prev": same_ex_ts / m if m else 0,
        "one_sided_msgs": ((~msgs["has_bid"]) | (~msgs["has_ask"])).mean() if m else 0,
        "identical_to_prev": repeat / m if m else 0,
        "median_ms_between_msgs": msgs["exchange_ts"].diff().median(),
        "far_rows": far_rows, "far_msgs": far_msgs,
    }


def day_stats(d: date, hours: list[int], source: str) -> dict | None:
    root = raw_root(source)
    dp = table_dir("depth", root=root) / f"{d:%Y-%m-%d}.parquet"
    tp = table_dir("trades", root=root) / f"{d:%Y-%m-%d}.parquet"
    if not dp.exists():
        print(f"{d}: no raw depth file, skipping")
        return None
    day0 = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)
    per_hour = []
    for h in hours:
        lo, hi = day0 + h * HOUR, day0 + (h + 1) * HOUR
        depth = (pl.scan_parquet(dp).filter((pl.col("timestamp_ms") >= lo) & (pl.col("timestamp_ms") < hi))
                 .select("timestamp_ms", "exchange_ts", "side", "price", "quantity", "last_update_id").collect())
        trades = (pl.scan_parquet(tp).filter((pl.col("timestamp_ms") >= lo) & (pl.col("timestamp_ms") < hi))
                  .select("timestamp_ms", "price").collect()) if tp.exists() else pl.DataFrame(
                      schema={"timestamp_ms": pl.Int64, "price": pl.Float64})
        if depth.height:
            per_hour.append(hour_stats(depth, trades))
    if not per_hour:
        return None
    out = {"day": str(d), "hours": len(per_hour)}
    for k in per_hour[0]:
        vals = [p[k] for p in per_hour if p[k] is not None]
        out[k] = sum(vals) / len(vals) if vals else None
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["tardis", "hf"], default="tardis")
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--hours", nargs="+", type=int, default=[0, 6, 12, 18], help="UTC hours to sample")
    a = p.parse_args()
    res = []
    for x in a.dates:
        print(f"{x} ...", flush=True)
        s = day_stats(date.fromisoformat(x), a.hours, a.source)
        if s:
            res.append(s)
    if not res:
        return
    df = pl.DataFrame(res)
    pl.Config.set_tbl_cols(-1)
    pl.Config.set_tbl_width_chars(250)
    pl.Config.set_float_precision(3)
    print("\nAverages per sampled hour:")
    print(df.select("day", "rows", "messages", "trades", "rows_per_msg", "distinct_exchange_ms"))
    print(df.select("day", "msgs_same_exchange_ms_as_prev", "one_sided_msgs", "identical_to_prev",
                    "median_ms_between_msgs", "far_rows", "far_msgs"))
    print("""
How to read it:
  rows, messages, trades     raw depth rows, messages (our ids) and trades per hour
  distinct_exchange_ms       distinct exchange timestamps (ms) per hour; if this did not change but
                             messages did, we are splitting messages that belong together
  msgs_same_exchange_ms...   share of messages with the same exchange ms as the previous one
  identical_to_prev          share of messages that repeat the previous message exactly (duplicates)
  far_rows / far_msgs        share of rows / messages more than $10 from the last trade (deep book)""")


if __name__ == "__main__":
    main()
