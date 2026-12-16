"""When to place a bid or ask: predict each simulated order's value directly.

Each order (rest up to W seconds, then cancel) gets a value in ticks:
    value = markout_H(fill) - fee   if filled within W   (+ = the mid moved our way)
          = 0                       if unfilled
A good moment to quote is one where the value is positive: the order fills and the mid then moves our way.

Models: linear (least squares), gbt (HistGradientBoostingRegressor), mlp (2 hidden layers, standardised inputs).
Features at placement, signed for the order's side: own_imb, own_depth_imb, own_ofi_1s/5s,
own_trade_imb_1s/5s, log_queue, spread, trade count / volume / volatility / jumps, touch and depth sizes
on both sides, age of each best price, and the queue position frac (from src.fast.simulator --fracs;
orders without it are at the back, frac = 1).

Walk-forward by day. Each test day's orders are ranked by prediction and the realised value of the
top 1% / 5% / 20% is reported. `oracle_pos_share` = share of orders with a positive realised value.

    python -m src.models.order_ev --source tardis
    python -m src.models.order_ev --source tardis --fills-dir data/fills_pos --positions 1"""
from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

from src.backtest.signal import SWEEP_EXTRA, sweep_frame
from src.config import PROCESSED_DIR
from src.features.dataset import build_day
from src.fills.simulator import FILLS_DIR, RULES
from src.models.fill import FILL_FEATURES, _h, enrich_day, fee_ticks, filled_within, simulated_days

SIDE_FREE = ("n_trades_1s", "log_vol_1s", "rv_5s", "rv_30s", "sweeps_30s", "time_since_sweep")
OWN_EXTRA = ("own_ofi_5s", "own_trade_imb_5s", "log_own_q", "log_other_q", "log_own_behind", "log_other_behind",
             "log_own_level_age", "log_other_level_age")
# frac = share of the level ahead at entry (0 = front, 1 = back); log_queue = log(size ahead)
FEATURES = ("frac", *FILL_FEATURES, *OWN_EXTRA, *SIDE_FREE)
TOPS = (0.01, 0.05, 0.20)


def enrich_more(orders: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """Adds the extra placement-time features (signed for the order's side)."""
    ds = build_day(events)
    sw = sweep_frame(events, ds).with_columns(ds.select("ofi_5s", "trade_imb_5s"))
    ev = events.sort("ts")
    ts = ev["ts"].to_numpy()
    ages = {}
    for col, name in (("best_bid", "bid_age"), ("best_ask", "ask_age")):
        px = ev[col].to_numpy()
        changed = np.r_[True, px[1:] != px[:-1]]
        since = np.maximum.accumulate(np.where(changed, ts, ts[0]))
        ages[name] = np.log1p((ts - since) / 1000.0)        # log(1 + seconds this best price has existed)
    sw = sw.with_columns(**{k: v for k, v in ages.items()})
    sw = sw.select("ts", "ofi_5s", "trade_imb_5s", *SWEEP_EXTRA, "bid_age", "ask_age").rename({"ts": "t_x"}).sort("t_x")
    o = orders.sort("t0").join_asof(sw, left_on="t0", right_on="t_x", strategy="backward")
    s = pl.when(pl.col("is_bid")).then(1.0).otherwise(-1.0)
    bid = pl.col("is_bid")
    return o.with_columns(
        (s * pl.col("ofi_5s")).alias("own_ofi_5s"),
        (s * pl.col("trade_imb_5s")).alias("own_trade_imb_5s"),
        pl.when(bid).then(pl.col("log_bid_q")).otherwise(pl.col("log_ask_q")).alias("log_own_q"),
        pl.when(bid).then(pl.col("log_ask_q")).otherwise(pl.col("log_bid_q")).alias("log_other_q"),
        pl.when(bid).then(pl.col("log_bid_behind")).otherwise(pl.col("log_ask_behind")).alias("log_own_behind"),
        pl.when(bid).then(pl.col("log_ask_behind")).otherwise(pl.col("log_bid_behind")).alias("log_other_behind"),
        pl.when(bid).then(pl.col("bid_age")).otherwise(pl.col("ask_age")).alias("log_own_level_age"),
        pl.when(bid).then(pl.col("ask_age")).otherwise(pl.col("bid_age")).alias("log_other_level_age"),
    )


def load(source: str = "tardis", days: list[date] | None = None, fills_root=FILLS_DIR,
         processed_root=PROCESSED_DIR, sample: float = 1.0, seed: int = 0) -> pl.DataFrame:
    """sample < 1 keeps that share of entry moments (with all their queue positions), to fit memory."""
    days = days or simulated_days(source, fills_root)
    parts = []
    for d in days:
        bp = processed_root / source / f"book_{d:%Y-%m-%d}.parquet"
        if not bp.exists():
            print(f"{d}: no processed book file, skipping")
            continue
        ev = pl.read_parquet(bp)
        o = pl.read_parquet(fills_root / source / f"orders_{d:%Y-%m-%d}.parquet")
        if "frac" not in o.columns:
            o = o.with_columns(pl.lit(1.0).alias("frac"))
        if sample < 1.0:
            keep = (pl.col("t0").hash(seed) % 1_000_000) < int(sample * 1_000_000)
            o = o.filter(keep)
        o = enrich_more(enrich_day(o, ev), ev).filter(pl.col("valid") & pl.col("complete"))
        # size ahead at entry = frac x level size (enrich_day assumed the back)
        o = o.with_columns((pl.col("frac") * pl.col("level0") + 1e-3).log().alias("log_queue"))
        parts.append(o.with_columns(pl.lit(d).alias("day")))
    if not parts:
        raise FileNotFoundError(f"No simulated days in {fills_root / source}")
    return pl.concat(parts, how="diagonal_relaxed")


def label(df: pl.DataFrame, rule: str, window_s: int, markout_s: int, fee_bps: float) -> pl.DataFrame:
    mo = f"mo_{_h(markout_s * 1000)}_{rule}"
    filled = filled_within(df, rule, window_s * 1000)
    return (df.with_columns(filled.alias("filled"))
              .with_columns(pl.when(pl.col("filled")).then(pl.col(mo) - fee_ticks(df, fee_bps))
                            .otherwise(0.0).alias("value"))
              .filter(pl.col("value").is_not_null()))


def _models():
    return {
        "linear": None,      # least squares, below
        "gbt": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                     min_samples_leaf=500, l2_regularization=1.0,
                                                     early_stopping=True, validation_fraction=0.1,
                                                     n_iter_no_change=20, random_state=0),
        "mlp": lambda: MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=4096,
                                    learning_rate_init=1e-3, max_iter=30, early_stopping=True,
                                    validation_fraction=0.1, n_iter_no_change=5, random_state=0),
    }


def _fit_predict(name, Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    if name == "linear":
        A = np.column_stack([np.ones(len(Ztr)), Ztr])
        coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        return coef[0] + Zte @ coef[1:]
    return _models()[name]().fit(Ztr, ytr).predict(Zte)


def walk_forward(df: pl.DataFrame, models=("linear", "gbt", "mlp"), max_train: int = 3_000_000,
                 verbose: bool = True) -> pl.DataFrame:
    """df must carry `value`. Trains on earlier days (the latest `max_train` orders)."""
    days = sorted(df["day"].unique().to_list())
    splits = ([(df.filter(pl.col("day") < d), df.filter(pl.col("day") == d), str(d)) for d in days[1:]]
              if len(days) > 1 else
              [(df.head(int(df.height * 0.7)), df.tail(df.height - int(df.height * 0.7)), f"{days[0]} (70/30)")])
    rows = []
    for tr, te, name in splits:
        t0 = time.time()
        tr = tr.tail(max_train)
        Xtr = tr.select(FEATURES).fill_null(0.0).fill_nan(0.0).to_numpy()
        Xte = te.select(FEATURES).fill_null(0.0).fill_nan(0.0).to_numpy()
        ytr, v = tr["value"].to_numpy(), te["value"].to_numpy()
        fr = te["frac"].to_numpy()
        r = {"test_day": name, "orders": te.height, "fill_rate": te["filled"].mean(),
             "value_all": v.mean(), "oracle_pos_share": float((v > 0).mean())}
        for m in models:
            p = _fit_predict(m, Xtr, ytr, Xte)
            r[f"corr_{m}"] = float(np.corrcoef(p, v)[0, 1])
            order = np.argsort(-p)
            for q in TOPS:
                k = max(1, int(len(v) * q))
                r[f"{m}_top{int(q * 100)}%"] = float(v[order[:k]].mean())
            k5 = max(1, int(len(v) * 0.05))
            r[f"{m}_top5%_mean_frac"] = float(fr[order[:k5]].mean())   # which queue positions it picks
            r[f"{m}_share_pred>0"] = float((p > 0).mean())
            r[f"{m}_value_if_pred>0"] = float(v[p > 0].mean()) if (p > 0).any() else None
        rows.append(r)
        if verbose:
            best = ", ".join(f"{m} top1% {r[f'{m}_top1%']:+.1f}" for m in models)
            print(f"  {name}: all orders {r['value_all']:+.2f} ticks/order; {best}  ({time.time() - t0:,.0f} s)",
                  flush=True)
    return pl.DataFrame(rows)


def by_position(df: pl.DataFrame) -> pl.DataFrame:
    """No model: value per queue position over all days."""
    return (df.group_by("frac").agg(pl.len().alias("orders"), pl.col("filled").mean().alias("filled"),
                                    (pl.col("value") > 0).mean().alias("share_value>0"),
                                    pl.col("value").mean().alias("ticks/order"),
                                    pl.col("value").filter(pl.col("filled")).mean().alias("ticks/fill"))
              .sort("frac"))


def summarise(wf: pl.DataFrame, models=("linear", "gbt", "mlp")) -> pl.DataFrame:
    rows = []
    for m in models:
        r = {"model": m, "corr": wf[f"corr_{m}"].mean(), "top5% avg position": wf[f"{m}_top5%_mean_frac"].mean()}
        for q in TOPS:
            c = f"{m}_top{int(q * 100)}%"
            r[f"top{int(q * 100)}% ticks/order"] = wf[c].mean()
            r[f"top{int(q * 100)}% days>0"] = int((wf[c] > 0).sum())
        rows.append(r)
    return pl.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="tardis")
    p.add_argument("--rule", choices=RULES, default="pess")
    p.add_argument("--window-s", type=int, default=5, help="cancel the order if not filled within this")
    p.add_argument("--markout-s", type=int, default=5, help="judge each fill by the mid this long after it")
    p.add_argument("--fee-bps", type=float, default=0.0)
    p.add_argument("--models", nargs="+", default=["linear", "gbt", "mlp"])
    p.add_argument("--fills-dir", type=Path, default=FILLS_DIR, help="where the simulated orders are (data/fills)")
    p.add_argument("--sample", type=float, default=1.0, help="share of entry moments to keep (memory)")
    p.add_argument("--positions", nargs="+", type=float, default=None,
                   help="keep only these queue positions (frac), e.g. 1 = back of the queue, what a new order gets")
    a = p.parse_args()
    pl.Config.set_tbl_rows(40).set_tbl_cols(-1).set_tbl_width_chars(240).set_float_precision(3)
    df = label(load(a.source, fills_root=a.fills_dir, sample=a.sample), a.rule, a.window_s, a.markout_s, a.fee_bps)
    if a.positions:
        df = df.filter(pl.col("frac").is_in(a.positions))
    print(f"{df.height:,} usable orders from {df['day'].n_unique()} days; rule {a.rule}, cancel after {a.window_s} s, "
          f"markout {a.markout_s} s, fee {a.fee_bps} bps")
    print(f"filled {df['filled'].mean():.1%}; value > 0 (filled AND mid moved our way) on "
          f"{(df['value'] > 0).mean():.2%} of orders; average {df['value'].mean():+.2f} ticks per order\n")
    if df["frac"].n_unique() > 1:
        print("=== by queue position at entry (frac = share of the level ahead of us; no model) ===")
        print(by_position(df))
        print()
    wf = walk_forward(df, tuple(a.models))
    print(wf)
    print("\n=== summary over test days (realised ticks per order of the orders the model ranks best) ===")
    print(summarise(wf, tuple(a.models)))
    print("""
How to read it:
  value         ticks per order placed: markout - fee if filled within the window, else 0
  topX%         realised average value of the X% of that day's orders the model scored highest
                (positive on many days = the model knows good moments to quote)
  days>0        test days on which that top slice made money
  oracle_pos_share  share of orders that turned out positive at all (an upper bound on what any model can pick)""")


if __name__ == "__main__":
    main()
