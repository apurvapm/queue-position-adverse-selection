"""Fill probability, markouts and expected value of the simulated resting orders.

Each order gets
  * features at entry, signed for its side ("own"): own_imb (queue imbalance, + when our side is bigger),
    own_depth_imb (5 levels), own_ofi_1s and own_trade_imb_1s (+ = pressure away from our price),
    log_queue (log BTC ahead), spread_ticks;
  * markouts per cancel rule, in ticks, + = good for us: bid (mid(t_fill + h) - price) / tick,
    ask (price - mid) / tick.
Orders rest for the full horizon, so P(fill within T) is the plain share filled (equal to Kaplan-Meier).

Policy "rest W seconds, cancel if unfilled, judge each fill at H":
    EV per order = P(fill within W) * E[markout_H - fee | fill]     (ticks)

    python -m src.models.fill --source tardis
    python -m src.models.fill --source tardis --rule pess --window-s 5 --markout-s 5 --fee-bps 0"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score

from src.config import PROCESSED_DIR, TICK
from src.features.dataset import build_day
from src.fills.simulator import FILLS_DIR, RULES

MARKOUTS_MS = (100, 1_000, 5_000, 30_000, 60_000)
FILL_FEATURES = ("own_imb", "own_depth_imb", "own_ofi_1s", "own_trade_imb_1s", "log_queue", "spread_ticks")
IMB_BINS = (-0.6, -0.2, 0.2, 0.6)


def _h(ms: int) -> str:
    return f"{ms // 1000}s" if ms % 1000 == 0 else f"{ms}ms"


def simulated_days(source: str = "tardis", root: Path = FILLS_DIR) -> list[date]:
    return sorted(date.fromisoformat(p.stem.removeprefix("orders_")) for p in (root / source).glob("orders_????-??-??.parquet"))


def enrich_day(orders: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """Adds entry features and markouts to one day's orders from that day's processed book."""
    ds = build_day(events)
    ts = ds["ts"].to_numpy()
    mid = ds["mid_price"].to_numpy()
    o = (orders.sort("t0")
         .join_asof(ds.select("ts", "queue_imb", "depth_imb_5", "ofi_1s", "trade_imb_1s").rename({"ts": "t_feat"}),
                    left_on="t0", right_on="t_feat", strategy="backward"))
    s = pl.when(pl.col("is_bid")).then(1.0).otherwise(-1.0)
    o = o.with_columns(
        (s * pl.col("queue_imb")).alias("own_imb"),
        (s * pl.col("depth_imb_5")).alias("own_depth_imb"),
        (s * pl.col("ofi_1s")).alias("own_ofi_1s"),
        (s * pl.col("trade_imb_1s")).alias("own_trade_imb_1s"),
        (pl.col("level0") + 1e-3).log().alias("log_queue"),
        pl.col("spread0_ticks").cast(pl.Float64).alias("spread_ticks"),
    )
    sign = np.where(o["is_bid"].to_numpy(), 1.0, -1.0)
    price = o["price"].to_numpy()
    t0 = o["t0"].to_numpy()
    new = {}
    for r in RULES:
        f = o[f"fill_ms_{r}"].to_numpy(allow_copy=True).astype(float)   # NaN if never filled
        tf = t0 + np.nan_to_num(f, nan=0.0)
        for h in MARKOUTS_MS:
            target = tf + h
            j = np.searchsorted(ts, target, side="right") - 1
            m = (sign * (mid[np.clip(j, 0, len(mid) - 1)] - price) / TICK)
            m[np.isnan(f) | (target > ts[-1]) | (j < 0)] = np.nan
            new[f"mo_{_h(h)}_{r}"] = m
    return o.with_columns([pl.Series(k, v).fill_nan(None) for k, v in new.items()])


def load_orders(source: str = "tardis", days: list[date] | None = None, usable_only: bool = True,
                fills_root: Path = FILLS_DIR, processed_root: Path = PROCESSED_DIR) -> pl.DataFrame:
    days = days or simulated_days(source, fills_root)
    parts = []
    for d in days:
        o = pl.read_parquet(fills_root / source / f"orders_{d:%Y-%m-%d}.parquet")
        bp = processed_root / source / f"book_{d:%Y-%m-%d}.parquet"
        if not bp.exists():
            print(f"{d}: no processed book file, skipping (run process_day)")
            continue
        o = enrich_day(o, pl.read_parquet(bp))
        if usable_only:
            o = o.filter(pl.col("valid") & pl.col("complete"))
        parts.append(o)
    if not parts:
        raise FileNotFoundError(f"No simulated days in {fills_root / source}. Run python -m src.fills.simulator first.")
    return pl.concat(parts, how="diagonal_relaxed")


# ----- tables -----
def filled_within(df: pl.DataFrame, rule: str, window_ms: int) -> pl.Expr:
    c = pl.col(f"fill_ms_{rule}")
    return c.is_not_null() & (c <= window_ms)


def fill_curve(df: pl.DataFrame, windows_s=(1, 5, 30, 60)) -> pl.DataFrame:
    """P(fill within T) for each cancel rule."""
    rows = []
    for r in RULES:
        row = {"rule": r}
        for w in windows_s:
            row[f"P(fill<={w}s)"] = df.select(filled_within(df, r, w * 1000).mean()).item()
        rows.append(row)
    return pl.DataFrame(rows)


def imb_bucket() -> pl.Expr:
    """Label like "1: <-0.6", "3: -0.2..0.2" (built by hand; polars' cut() API keeps changing)."""
    edges = (-np.inf, *IMB_BINS, np.inf)
    names = [f"{i + 1}: " + ("<" + str(hi) if lo == -np.inf else ">" + str(lo) if hi == np.inf else f"{lo}..{hi}")
             for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
    e = pl.when(pl.col("own_imb") < edges[1]).then(pl.lit(names[0]))
    for k in range(1, len(names)):
        e = e.when(pl.col("own_imb") < edges[k + 1]).then(pl.lit(names[k]))
    return e.otherwise(None).alias("own_imb_bucket")


def by_bucket(df: pl.DataFrame, rule: str, window_s: int, markout_s: int, fee_bps: float = 0.0) -> pl.DataFrame:
    """Fill probability, markout and EV per order, by our side's queue imbalance at entry."""
    w, mo = window_s * 1000, f"mo_{_h(markout_s * 1000)}_{rule}"
    fee = fee_ticks(df, fee_bps)
    d = df.with_columns(imb_bucket(), filled_within(df, rule, w).alias("filled"),
                        (pl.col(mo) - fee).alias("net"))
    return (d.group_by("own_imb_bucket").agg(
                pl.len().alias("orders"),
                pl.col("filled").mean().alias(f"P(fill<={window_s}s)"),
                pl.col("net").filter(pl.col("filled")).mean().alias(f"markout_{markout_s}s|fill"),
                pl.when(pl.col("filled")).then(pl.col("net")).otherwise(0.0).mean().alias("EV/order"))
            .drop_nulls("own_imb_bucket")   # first moments of a day have no features yet
            .sort("own_imb_bucket"))


def markout_table(df: pl.DataFrame, rule: str) -> pl.DataFrame:
    """Average markout (ticks) at each horizon for fills under one rule, by how the order filled."""
    k = f"kind_{rule}"
    aggs = [pl.len().alias("fills")] + [pl.col(f"mo_{_h(h)}_{rule}").mean().alias(_h(h)) for h in MARKOUTS_MS]
    by_kind = df.filter(pl.col(k).is_not_null()).group_by(k).agg(aggs).rename({k: "fill_kind"})
    total = df.filter(pl.col(k).is_not_null()).select(aggs).with_columns(pl.lit("all").alias("fill_kind"))
    return pl.concat([by_kind.sort("fill_kind"), total.select(by_kind.columns)])


def fee_ticks(df: pl.DataFrame, fee_bps: float) -> pl.Expr:
    return pl.col("price") * fee_bps * 1e-4 / TICK


# ----- walk-forward: P(fill within W) and E[markout | fill], then quote only if EV > 0 -----
def _X(df: pl.DataFrame) -> np.ndarray:
    return df.select(FILL_FEATURES).fill_null(0.0).to_numpy()


def walk_forward(df: pl.DataFrame, rule: str = "prop", window_s: int = 5, markout_s: int = 5,
                 fee_bps: float = 0.0, min_train_days: int = 1) -> pl.DataFrame:
    """Trains on all earlier days, tests on the next (one day: first 70% / last 30%)."""
    w, mo = window_s * 1000, f"mo_{_h(markout_s * 1000)}_{rule}"
    d = (df.with_columns(filled_within(df, rule, w).alias("filled"))
           .with_columns(pl.when(pl.col("filled")).then(pl.col(mo) - fee_ticks(df, fee_bps)).otherwise(0.0).alias("value"))
           .filter(pl.col("value").is_not_null()))
    days = sorted(d["day"].unique().to_list())
    splits = ([(d.filter(pl.col("day") < day), d.filter(pl.col("day") == day), str(day)) for day in days[min_train_days:]]
              if len(days) > 1 else
              [(d.head(int(d.height * 0.7)), d.tail(d.height - int(d.height * 0.7)), f"{days[0]} (70/30)")])
    rows = []
    for tr, te, name in splits:
        if tr.is_empty() or te.is_empty() or tr["filled"].n_unique() < 2:
            continue
        Xtr, Xte = _X(tr), _X(te)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
        clf = LogisticRegression(max_iter=1000).fit((Xtr - mu) / sd, tr["filled"].to_numpy())
        p = clf.predict_proba((Xte - mu) / sd)[:, 1]
        trf = tr.filter(pl.col("filled"))
        reg = LinearRegression().fit((_X(trf) - mu) / sd, trf["value"].to_numpy())
        m = reg.predict((Xte - mu) / sd)
        ev_pred = p * m
        y, v = te["filled"].to_numpy(), te["value"].to_numpy()
        fm = y.astype(bool)
        sel = ev_pred > 0
        rows.append({
            "test_day": name, "orders": te.height,
            "fill_rate": y.mean(),
            "auc_fill": roc_auc_score(y, p) if 0 < y.mean() < 1 else None,
            "corr_markout": float(np.corrcoef(m[fm], v[fm])[0, 1]) if fm.sum() > 2 else None,
            "EV_all": v.mean(),                       # quote every time
            "share_quoted": sel.mean(),               # quote only when predicted EV > 0
            "EV_selected": v[sel].mean() if sel.any() else None,
            "EV_per_order_selective": (v * sel).mean(),
        })
    return pl.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="tardis")
    p.add_argument("--rule", choices=RULES, default="pess")
    p.add_argument("--window-s", type=int, default=5, help="cancel the order if not filled within this")
    p.add_argument("--markout-s", type=int, default=5, help="judge each fill by the mid this long after it")
    p.add_argument("--fee-bps", type=float, default=0.0, help="maker fee in basis points (negative = rebate)")
    a = p.parse_args()
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(-1)
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_float_precision(3)

    df = load_orders(a.source)
    print(f"{df.height:,} usable orders from {df['day'].n_unique()} day(s)\n")
    print("=== P(fill within T), by cancel rule ===")
    print(fill_curve(df))
    print(f"\n=== markouts in ticks (+ = good for us), rule {a.rule} ===")
    print(markout_table(df, a.rule))
    print(f"\n=== by our side's queue imbalance at entry (+ = our side bigger), rule {a.rule}, "
          f"cancel after {a.window_s}s, markout {a.markout_s}s, fee {a.fee_bps} bps ===")
    print(by_bucket(df, a.rule, a.window_s, a.markout_s, a.fee_bps))
    sides = [by_bucket(df.filter(pl.col("is_bid") == side), a.rule, a.window_s, a.markout_s, a.fee_bps)
             .select("own_imb_bucket", pl.col("EV/order").alias(f"EV/order {name}"))
             for side, name in ((True, "bids"), (False, "asks"))]
    print(sides[0].join(sides[1], on="own_imb_bucket", how="full", coalesce=True).sort("own_imb_bucket"))
    print(f"\n=== walk-forward: fill model, markout model, and quoting only when predicted EV > 0 ===")
    print(walk_forward(df, a.rule, a.window_s, a.markout_s, a.fee_bps))
    print("""
How to read it:
  P(fill<=T)        share of orders filled within T seconds (pess/prop/opt = cancel rule)
  markout columns   average mid move after the fill, in ticks, signed for us. A fill at the
                    touch starts at +0.5 (half the spread); falling below 0 = adverse selection.
  EV/order          ticks earned per order placed (unfilled orders count as 0)
  auc_fill          how well the model ranks which orders fill (0.5 = no skill)
  EV_selected       average value of the orders the model chose to place""")


if __name__ == "__main__":
    main()
