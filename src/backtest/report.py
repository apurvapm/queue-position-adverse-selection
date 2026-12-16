"""Market-making backtest report: PnL per agent, fee level and queue rule, plus walk-forward.

    python -m src.backtest.report --source tardis
    python -m src.backtest.report --source tardis --fees-bps -0.5 0 1 2 --taker-bps 5

PnL per day, USDT, at the order size used (default 0.001 BTC):
  gross = cash + end position x end mid
  net   = gross - maker fee x traded notional
  flat  = net - cost of closing the end position at market (half spread + taker fee)
Walk-forward: for each test day, take the settings with the best average net PnL on all earlier days
(same queue rule and latency) and report their PnL on the test day. Days with > 5% of fills while the
book lagged are flagged."""
from __future__ import annotations

import argparse

import polars as pl

from src.backtest.run import BT_DIR
from src.config import TICK

pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_width_chars(200)
pl.Config.set_float_precision(3)


def load(source: str, name: str = "v2") -> pl.DataFrame:
    d = BT_DIR / source / name if name else BT_DIR / source
    files = sorted(d.glob("summary_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no results in {d}; run python -m src.backtest.run first")
    s = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed").sort("day", "agent")
    if "strategy" not in s.columns:   # first version: the only strategy knob was min_imb
        s = s.with_columns(pl.when(pl.col("min_imb") < -1).then(pl.lit("always"))
                           .otherwise(pl.format("imb>={}", pl.col("min_imb"))).alias("strategy"))
    if "front" not in s.columns:
        s = s.with_columns(pl.lit("none").alias("front"))
    return s


def with_pnl(s: pl.DataFrame, fee_bps: float, taker_bps: float) -> pl.DataFrame:
    return s.with_columns(
        (pl.col("pnl_gross") - fee_bps * 1e-4 * pl.col("notional")).alias("net"),
    ).with_columns(
        (pl.col("net") - pl.col("pos_end").abs() * (TICK / 2 + taker_bps * 1e-4 * pl.col("mid_end"))).alias("flat"),
        # PnL per filled order, in ticks
        (pl.col("net") / (pl.col("volume") / pl.col("size")).clip(lower_bound=1) / (TICK * pl.col("size")))
        .alias("ticks_per_fill"),
    )


def agent_table(s: pl.DataFrame) -> pl.DataFrame:
    return (s.group_by("rule", "latency_ms", "strategy")
            .agg(pl.col("net").mean().alias("net/day"), pl.col("net").std().alias("sd"),
                 (pl.col("net") > 0).sum().alias("days+"), pl.len().alias("days"),
                 pl.col("flat").mean().alias("flat/day"),
                 (pl.col("volume") / pl.col("size")).mean().alias("fills/day"),
                 pl.col("ticks_per_fill").mean().alias("ticks/fill"),
                 pl.col("max_abs_pos").mean().alias("avg max|pos|"),
                 (pl.col("cancels") / pl.col("sent").clip(lower_bound=1)).mean().alias("cancel/sent"))
            .sort("rule", "latency_ms", "strategy"))


def walk_forward(s: pl.DataFrame) -> pl.DataFrame:
    days = sorted(s["day"].unique().to_list())
    out = []
    # queue-priority modes are separate worlds: walk-forward within each
    for (rule, lat, front), g in s.group_by("rule", "latency_ms", "front"):
        base_name = "off0|nosig" + ("" if front == "none" else f"|front_{front}")
        for i, d in enumerate(days[1:], start=1):
            past = g.filter(pl.col("day") < d).group_by("strategy").agg(pl.col("net").mean().alias("m"))
            pick = past.sort("m", descending=True)["strategy"][0]
            today = g.filter(pl.col("day") == d)
            chosen = today.filter(pl.col("strategy") == pick)["net"]
            base = today.filter(pl.col("strategy").is_in(["always", base_name]))["net"]
            out.append({"rule": rule, "latency_ms": lat, "front": front, "day": d, "picked": pick,
                        "net_walk_forward": chosen[0] if len(chosen) else None,
                        "net_always_quote": base[0] if len(base) else None,
                        "net_best_hindsight": today["net"].max()})
    if not out:
        return pl.DataFrame(schema={"rule": pl.Utf8, "latency_ms": pl.Int64, "front": pl.Utf8, "day": pl.Date, "picked": pl.Utf8,
                                    "net_walk_forward": pl.Float64, "net_always_quote": pl.Float64,
                                    "net_best_hindsight": pl.Float64})
    return pl.DataFrame(out).sort("rule", "latency_ms", "front", "day")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="tardis")
    p.add_argument("--fees-bps", nargs="+", type=float, default=[0.0, 1.0, 2.0],
                   help="maker fees to report ; the first is the headline. No rebate by default: profit must not depend on one")
    p.add_argument("--taker-bps", type=float, default=5.0, help="for closing the end-of-day position")
    p.add_argument("--name", default="v2", help="results folder under data/backtest/{source}/ ('' = first run)")
    a = p.parse_args()
    raw = load(a.source, a.name)
    ndays = raw["day"].n_unique()
    size = raw["size"][0]
    print(f"{ndays} day(s), {raw['agent'].n_unique()} agents, order size {size:g} BTC. PnL in USDT per day "
          f"for that size (x{1 / size:,.0f} for 1 BTC orders, if the queue model still held).")
    bad = raw.group_by("day").agg(pl.col("invalid_fill_share").max()).filter(pl.col("invalid_fill_share") > 0.05)
    if bad.height:
        print(f"note: {bad.height} day(s) with >5% of fills while our book lagged: {bad['day'].to_list()}")

    if "auc_down" in raw.columns:
        m = (raw.group_by("day").agg(pl.col("corr_test", "auc_down", "auc_up", "rate_down", "rate_up").first())
             .sort("day").drop_nulls("corr_test"))
        if m.height:
            print("\nmodels on each unseen test day (fitted on earlier days only):")
            print("  corr_test = corr(signal z, next-1s mid move); auc_down/up = sweep classifier AUC (0.5 = useless);"
                  " rate = share of seconds with a sweep")
            print(m)
            print(m.select(pl.col("corr_test", "auc_down", "auc_up").mean()).with_columns(pl.lit("mean").alias("day")))

    for k, fee in enumerate(a.fees_bps):
        s = with_pnl(raw, fee, a.taker_bps)
        print(f"\n=== maker fee {fee:+g} bps: per agent, averaged over days ===")
        t = agent_table(s)
        print(t if k == 0 else t.select("rule", "latency_ms", "strategy", "net/day", "days+", "flat/day", "ticks/fill"))
        wf = walk_forward(s)
        tot = (wf.group_by("rule", "latency_ms", "front")
               .agg(pl.len().alias("test_days"),
                    pl.col("net_walk_forward").sum().alias("walk_forward_total"),
                    (pl.col("net_walk_forward") > 0).sum().alias("wf_days+"),
                    pl.col("net_always_quote").sum().alias("always_quote_total"),
                    pl.col("net_best_hindsight").sum().alias("hindsight_total(cheating)"))
               .sort("rule", "latency_ms", "front"))
        print(f"\n--- walk-forward (filter chosen on earlier days only), fee {fee:+g} bps, totals over test days ---")
        print(tot)
        if k == 0:
            print("\nper test day, pess rule, lowest latency:")
            lat0 = wf["latency_ms"].min()
            print(wf.filter((pl.col("rule") == "pess") & (pl.col("latency_ms") == lat0))
                  .select("front", "day", "picked", "net_walk_forward", "net_always_quote", "net_best_hindsight"))

    print("""
How to read it:
  net/day      average daily PnL in USDT after the maker fee, end position marked at mid
  flat/day     same, but the end-of-day position is closed with a market order (half spread + taker fee)
  ticks/fill   net PnL per filled order, in ticks ($0.10). Earning the half spread on every fill (1-tick spread) = +0.5 per fill
  days+        days with positive net PnL
  strategy     off0/off1 = join the touch / rest 1 tick behind it; nosig or z>=c = model-signal filter
               (bid only if z >= c, ask only if z <= -c); imb>=x = queue-imbalance filter (first run);
               sw<=r = sweep filter: no bid when a down sweep (best bid falls >= 10 ticks in 1 s) is more than
               r x as likely as usual, no ask when an up sweep is; the side that reduces the position is always quoted;
               front_new / front_all = IDEALISED queue priority (an upper bound): first in every new touch level /
               never anybody ahead of us. Walk-forward picks settings within each front mode separately
  walk_forward_total   the honest number: filter chosen only from earlier days, summed over test days
  hindsight_total      best agent picked AFTER seeing each day: an upper bound, not achievable""")


if __name__ == "__main__":
    main()
