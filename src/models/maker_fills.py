"""Real fills only: how did the maker of every real trade do, and what conditions came before the good ones?

Every trade fills a resting order: a sell (buyer_maker = True) fills a BID, a buy fills an ASK.
Maker markout at h, + = the maker gained: (mid(t + h) - price) / tick for a bid, (price - mid) / tick for an ask.

Each print is tagged with its aggressive order (same timestamp and side): total size, levels cleared,
and whether the print was at the first level hit. Features come from the book row strictly before the
trade, signed for the maker's side. With placements (src.fast.level_history) the same features are
added at the moment the maker's order was placed (p_*), plus its distance from the best price and the
BTC ahead of it.

Gradient-boosted trees predict the maker markout walk-forward by day (70/30 on a single day).

    python -m src.models.maker_fills --source tardis --dates 2026-01-01 2026-09-01
    python -m src.models.maker_fills --source tardis --placement --sample 0.3 --save data/maker/prints.parquet"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from src.backtest.signal import SWEEP_EXTRA, sweep_frame
from src.config import PROCESSED_DIR, TICK, raw_root, table_dir
from src.data.loader import event_time
from src.features.dataset import build_day, processed_days

HORIZONS_MS = (100, 1_000, 5_000, 30_000)
PRE = ("own_imb", "own_depth_imb", "own_ofi_1s", "own_ofi_5s", "own_trade_imb_1s", "own_trade_imb_5s",
       "spread_ticks", "log_own_q", "log_other_q", "log_own_behind", "log_other_behind",
       "log_own_level_age", "n_trades_1s", "log_vol_1s", "rv_5s", "rv_30s", "sweeps_30s", "time_since_sweep")


def _trade_cols(d: date, source: str) -> list[str]:
    return pl.scan_parquet(table_dir("trades", root=raw_root(source)) / f"{d:%Y-%m-%d}.parquet").collect_schema().names()


def _h(ms: int) -> str:
    return f"{ms // 1000}s" if ms % 1000 == 0 else f"{ms}ms"


def book_features(events: pl.DataFrame) -> pl.DataFrame:
    """Per processed book row: mid, and the pre-trade features for both sides."""
    ev = events.sort("ts")
    ds = build_day(ev)
    sw = sweep_frame(ev, ds)
    ts = ev["ts"].to_numpy()
    out = {"ts": ts, "mid": ev["mid_price"].to_numpy()}
    for col, name in (("best_bid", "bid_age"), ("best_ask", "ask_age")):
        px = ev[col].to_numpy()
        changed = np.r_[True, px[1:] != px[:-1]]
        out[name] = np.log1p((ts - np.maximum.accumulate(np.where(changed, ts, ts[0]))) / 1000.0)
    return pl.concat([pl.DataFrame(out),
                      ds.select("queue_imb", "depth_imb_5", "ofi_1s", "ofi_5s", "trade_imb_1s", "trade_imb_5s",
                                "spread_ticks"),
                      sw.select(*SWEEP_EXTRA)], how="horizontal")


PLACE_COLS = ("status", "level_qty_before", "level_birth", "t_place_pess", "t_place_opt", "ahead_place_pess",
              "ahead_place_opt", "dist_place_pess", "dist_place_opt")


def maker_prints(d: date, source: str, processed_root: Path = PROCESSED_DIR,
                 placements: pl.DataFrame | None = None) -> pl.DataFrame:
    """placements: src.fast.level_history.day_placements for the same day (optional)."""
    root = raw_root(source)
    tr = (event_time(pl.scan_parquet(table_dir("trades", root=root) / f"{d:%Y-%m-%d}.parquet"))
          .select(pl.col("trade_id") if "trade_id" in _trade_cols(d, source) else pl.lit(None, pl.Int64).alias("trade_id"),
                  "ts", "price", "quantity", "buyer_maker").collect().sort("ts"))
    ev = pl.read_parquet(processed_root / source / f"book_{d:%Y-%m-%d}.parquet")
    bf = book_features(ev)
    tr = tr.filter((pl.col("ts") >= bf["ts"][0]) & (pl.col("ts") <= bf["ts"][-1]))
    # prints with the same timestamp and side = one aggressive order
    tr = tr.with_columns(pl.col("buyer_maker").alias("maker_bid"))
    agg = (tr.group_by("ts", "maker_bid", maintain_order=True)
             .agg(pl.col("quantity").sum().alias("taker_qty"), pl.col("price").n_unique().alias("levels_cleared"),
                  pl.col("price").max().alias("pmax"), pl.col("price").min().alias("pmin")))
    tr = tr.join(agg, on=["ts", "maker_bid"], how="left").with_columns(
        # first level hit = highest price for a sell, lowest for a buy
        pl.when(pl.col("maker_bid")).then(pl.col("price") == pl.col("pmax"))
          .otherwise(pl.col("price") == pl.col("pmin")).alias("at_first_level"))
    # markouts from the book
    bts, mid = bf["ts"].to_numpy(), bf["mid"].to_numpy()
    t, p = tr["ts"].to_numpy(), tr["price"].to_numpy()
    sign = np.where(tr["maker_bid"].to_numpy(), 1.0, -1.0)
    cols = {}
    for h in HORIZONS_MS:
        j = np.searchsorted(bts, t + h, side="right") - 1
        m = sign * (mid[np.clip(j, 0, len(mid) - 1)] - p) / TICK
        m[(t + h > bts[-1]) | (j < 0)] = np.nan
        cols[f"mo_{_h(h)}"] = m
    tr = tr.with_columns([pl.Series(k, v).fill_nan(None) for k, v in cols.items()])
    tr = _own_features(tr.sort("ts"), bf, "ts")
    if placements is not None:
        tr = tr.join(placements.select("trade_id", *PLACE_COLS), on="trade_id", how="left")
        # the same features at the (pess) placement moment, prefixed p_
        has = tr.filter(pl.col("t_place_pess").is_not_null()).sort("t_place_pess")
        has = _own_features(has.select("trade_id", "maker_bid", "t_place_pess"), bf, "t_place_pess")
        tr = tr.join(has.select("trade_id", *[pl.col(c).alias(f"p_{c}") for c in PRE]), on="trade_id", how="left")
    # keep only what the analysis uses, as float32, so many days fit in memory
    keep = ["trade_id", "ts", "price", "quantity", "maker_bid", "taker_qty", "levels_cleared", "at_first_level",
            *cols, *PRE, *(c for c in PLACE_COLS if c in tr.columns), *(c for c in tr.columns if c.startswith("p_"))]
    tr = tr.select(keep).with_columns(pl.col(pl.Float64).exclude("price", "quantity", "taker_qty").cast(pl.Float32))
    return tr.with_columns(pl.lit(d).alias("day"))


def _own_features(tr: pl.DataFrame, bf: pl.DataFrame, at: str) -> pl.DataFrame:
    """Book features from the row strictly before `at`, signed for the maker's side."""
    pre = bf.with_columns((pl.col("ts") + 1).alias("t_feat")).drop("ts").sort("t_feat")
    tr = tr.join_asof(pre, left_on=at, right_on="t_feat", strategy="backward")
    s = pl.when(pl.col("maker_bid")).then(1.0).otherwise(-1.0)
    b = pl.col("maker_bid")
    return tr.with_columns(
        (s * pl.col("queue_imb")).alias("own_imb"), (s * pl.col("depth_imb_5")).alias("own_depth_imb"),
        (s * pl.col("ofi_1s")).alias("own_ofi_1s"), (s * pl.col("ofi_5s")).alias("own_ofi_5s"),
        (s * pl.col("trade_imb_1s")).alias("own_trade_imb_1s"), (s * pl.col("trade_imb_5s")).alias("own_trade_imb_5s"),
        pl.when(b).then(pl.col("log_bid_q")).otherwise(pl.col("log_ask_q")).alias("log_own_q"),
        pl.when(b).then(pl.col("log_ask_q")).otherwise(pl.col("log_bid_q")).alias("log_other_q"),
        pl.when(b).then(pl.col("log_bid_behind")).otherwise(pl.col("log_ask_behind")).alias("log_own_behind"),
        pl.when(b).then(pl.col("log_ask_behind")).otherwise(pl.col("log_bid_behind")).alias("log_other_behind"),
        pl.when(b).then(pl.col("bid_age")).otherwise(pl.col("ask_age")).alias("log_own_level_age"),
    )


def _size_bucket() -> pl.Expr:
    q = pl.col("taker_qty")
    return (pl.when(q < 0.01).then(pl.lit("a <0.01"))
              .when(q < 0.1).then(pl.lit("b 0.01-0.1"))
              .when(q < 1).then(pl.lit("c 0.1-1"))
              .when(q < 5).then(pl.lit("d 1-5"))
              .otherwise(pl.lit("e >=5")).alias("taker_order_BTC"))


def tables(df: pl.DataFrame, h: str = "5s") -> dict[str, pl.DataFrame]:
    mo = f"mo_{h}"
    agg = [pl.len().alias("prints"), pl.col("quantity").sum().alias("BTC"),
           (pl.col(mo) > 0).mean().alias("share_good"),
           pl.col(mo).mean().alias("ticks/print"),
           ((pl.col(mo) * pl.col("quantity")).sum() / pl.col("quantity").sum()).alias("ticks/BTC")]
    return {
        "overall": df.select(agg),
        "by taker order size": df.group_by(_size_bucket()).agg(agg).sort("taker_order_BTC"),
        "by levels cleared": df.group_by(pl.col("levels_cleared").clip(upper_bound=5)).agg(agg).sort("levels_cleared"),
        "first level vs deeper": df.group_by("at_first_level").agg(agg).sort("at_first_level"),
        "by own imbalance before": df.group_by(pl.col("own_imb").cut([-0.6, -0.2, 0.2, 0.6]).alias("own_imb"))
                                     .agg(agg).sort("own_imb"),
    }


def placement_tables(df: pl.DataFrame, h: str = "5s", rule: str = "pess") -> dict[str, pl.DataFrame]:
    """Good vs bad real fills by how and when the filled order was placed (needs placements)."""
    mo = f"mo_{h}"
    d = df.filter(pl.col("status") == 0).drop_nulls(mo)
    agg = [pl.len().alias("prints"), pl.col("quantity").sum().alias("BTC"),
           (pl.col(mo) > 0).mean().alias("share_good"),
           ((pl.col(mo) * pl.col("quantity")).sum() / pl.col("quantity").sum()).alias("ticks/BTC"),
           ((pl.col("mo_1s") * pl.col("quantity")).sum() / pl.col("quantity").sum()).alias("ticks/BTC_1s")]
    wait = (pl.col("ts") - pl.col(f"t_place_{rule}"))
    wait_b = (pl.when(pl.col(f"t_place_{rule}").is_null()).then(pl.lit("? before data"))
              .when(wait < 100).then(pl.lit("a <0.1s")).when(wait < 1_000).then(pl.lit("b 0.1-1s"))
              .when(wait < 10_000).then(pl.lit("c 1-10s")).when(wait < 60_000).then(pl.lit("d 10-60s"))
              .when(wait < 600_000).then(pl.lit("e 1-10min")).otherwise(pl.lit("f >10min")).alias("waited"))
    dist = pl.col(f"dist_place_{rule}")
    dist_b = (pl.when(pl.col(f"t_place_{rule}").is_null()).then(pl.lit("? before data"))
              .when(dist < 0).then(pl.lit("a made a new best price")).when(dist == 0).then(pl.lit("b joined best price"))
              .when(dist == 1).then(pl.lit("c 1 tick behind")).when(dist <= 5).then(pl.lit("d 2-5 ticks behind"))
              .when(dist <= 50).then(pl.lit("e 6-50 ticks behind")).otherwise(pl.lit("f >50 ticks behind")).alias("placed_at"))
    ah = pl.col(f"ahead_place_{rule}")
    ah_b = (pl.when(pl.col(f"t_place_{rule}").is_null()).then(pl.lit("? before data"))
            .when(ah <= 1e-9).then(pl.lit("a nobody (front)")).when(ah < 0.1).then(pl.lit("b <0.1 BTC"))
            .when(ah < 1).then(pl.lit("c 0.1-1")).when(ah < 5).then(pl.lit("d 1-5")).otherwise(pl.lit("e >=5")).alias("ahead_at_placing"))
    return {f"how long the order waited ({rule})": d.group_by(wait_b).agg(agg).sort("waited"),
            f"where it was placed ({rule})": d.group_by(dist_b).agg(agg).sort("placed_at"),
            f"BTC ahead when placed ({rule})": d.group_by(ah_b).agg(agg).sort("ahead_at_placing")}


def placement_features(df: pl.DataFrame, h: str = "5s") -> pl.DataFrame:
    """Mean of each feature at placement (pess) for good vs bad fills, and its correlation with the markout."""
    mo = f"mo_{h}"
    d = df.filter(pl.col("status") == 0).drop_nulls([mo, "t_place_pess"])
    rows = []
    for c in PRE:
        x = d[f"p_{c}"].fill_nan(None)
        ok = x.is_not_null()
        xv, yv = x.filter(ok).to_numpy(), d[mo].filter(ok).to_numpy()
        good = yv > 0
        rows.append({"feature_at_placement": c, "mean_good": float(xv[good].mean()), "mean_bad": float(xv[~good].mean()),
                     "corr_with_markout": float(np.corrcoef(xv, yv)[0, 1]) if xv.std() > 0 else np.nan})
    return pl.DataFrame(rows).sort(pl.col("corr_with_markout").abs(), descending=True)


def _place_X(d: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """What was known when the order was placed: book features then (p_*), distance from the best price
    (-1 = new best) and BTC ahead."""
    cols = [*(f"p_{c}" for c in PRE), "dist_place_pess", "log_ahead_place"]
    X = (d.with_columns(pl.col("dist_place_pess").clip(-1, 100).cast(pl.Float64),
                        pl.col("ahead_place_pess").cast(pl.Float64).log1p().alias("log_ahead_place"))
          .select(cols).fill_null(0.0).fill_nan(0.0).to_numpy())
    return X, cols


def placement_model(df: pl.DataFrame, h: str = "5s", seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Which conditions at placement make a fill bad? Walk-forward by day (70/30 on a single day).
    Label = maker markout at h. Returns per test day: corr and realised ticks/fill of the best / worst
    rated fills; permutation importance; the top 3 features in quintiles with realised ticks/fill."""
    mo = f"mo_{h}"
    d = df.filter((pl.col("status") == 0) & pl.col("t_place_pess").is_not_null()).drop_nulls(mo).sort("ts")
    days = sorted(d["day"].unique().to_list())
    splits = ([(d.filter(pl.col("day") < x), d.filter(pl.col("day") == x), str(x)) for x in days[1:]]
              if len(days) > 1 else
              [(d.head(int(d.height * 0.7)), d.tail(d.height - int(d.height * 0.7)), f"{days[0]} (70/30)")])
    rng = np.random.default_rng(seed)
    rows, imps, tests = [], [], []
    for tr, te, name in splits:
        if tr.height > 2_000_000:
            tr = tr.sample(2_000_000, seed=seed)
        Xtr, cols = _place_X(tr)
        Xte, _ = _place_X(te)
        y, v = tr[mo].to_numpy(), te[mo].to_numpy()
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
        A = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        gbt = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=1000,
                                            early_stopping=True, validation_fraction=0.1, random_state=seed).fit(Xtr, y)
        preds = {"linear": coef[0] + ((Xte - mu) / sd) @ coef[1:], "gbt": gbt.predict(Xte)}
        r = {"test_day": name, "fills": te.height, "all": float(v.mean())}
        for m, p in preds.items():
            r[f"corr_{m}"] = float(np.corrcoef(p, v)[0, 1])
            o = np.argsort(-p)
            n = len(v)
            r[f"{m}_best20%"] = float(v[o[:n // 5]].mean())
            r[f"{m}_best50%"] = float(v[o[:n // 2]].mean())
            r[f"{m}_worst20%"] = float(v[o[-(n // 5):]].mean())
        rows.append(r)
        # importance: shuffle one feature at a time on a sample of the test day
        k = rng.choice(len(v), size=min(len(v), 300_000), replace=False)
        Xs, vs = Xte[k].copy(), v[k]
        base = np.corrcoef(gbt.predict(Xs), vs)[0, 1]
        for j, c in enumerate(cols):
            keep = Xs[:, j].copy()
            Xs[:, j] = rng.permutation(keep)
            imps.append({"feature": c, "test_day": name, "drop": float(base - np.corrcoef(gbt.predict(Xs), vs)[0, 1])})
            Xs[:, j] = keep
        tests.append(te.with_columns(pl.Series("pred_gbt", preds["gbt"])))
    imp = (pl.DataFrame(imps).group_by("feature").agg(pl.col("drop").mean().alias("mean_corr_drop"))
             .sort("mean_corr_drop", descending=True))
    te = pl.concat(tests, how="diagonal_relaxed")
    Xt, cols = _place_X(te)
    bins = []
    for c in imp["feature"].head(3).to_list():
        x = Xt[:, cols.index(c)]
        q = np.unique(np.quantile(x, [0.2, 0.4, 0.6, 0.8]))
        b = np.searchsorted(q, x, side="right")
        t = (pl.DataFrame({"bin": b, "x": x, "v": te[mo].to_numpy(), "qty": te["quantity"].to_numpy()})
               .group_by("bin").agg(pl.len().alias("fills"), pl.col("x").min().alias("from"), pl.col("x").max().alias("to"),
                                    (pl.col("v") > 0).mean().alias("share_good"), pl.col("v").mean().alias("ticks/fill"))
               .sort("bin").with_columns(pl.lit(c).alias("feature")))
        bins.append(t)
    return pl.DataFrame(rows), imp, pl.concat(bins)


def walk_forward(df: pl.DataFrame, h: str = "5s") -> pl.DataFrame:
    mo = f"mo_{h}"
    d = df.drop_nulls(mo)
    days = sorted(d["day"].unique().to_list())
    splits = ([(d.filter(pl.col("day") < x), d.filter(pl.col("day") == x), str(x)) for x in days[1:]]
              if len(days) > 1 else
              [(d.head(int(d.height * 0.7)), d.tail(d.height - int(d.height * 0.7)), f"{days[0]} (70/30)")])
    rows = []
    for tr, te, name in splits:
        if tr.height > 2_000_000:
            tr = tr.sample(2_000_000, seed=0)
        Xtr = tr.select(PRE).fill_null(0.0).fill_nan(0.0).to_numpy()
        Xte = te.select(PRE).fill_null(0.0).fill_nan(0.0).to_numpy()
        y, v = tr[mo].to_numpy(), te[mo].to_numpy()
        r = {"test_day": name, "prints": te.height, "all": v.mean(), "share_good": (v > 0).mean()}
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
        A = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        preds = {"linear": coef[0] + ((Xte - mu) / sd) @ coef[1:]}
        preds["gbt"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                     min_samples_leaf=500, early_stopping=True,
                                                     validation_fraction=0.1, random_state=0).fit(Xtr, y).predict(Xte)
        for m, p in preds.items():
            r[f"corr_{m}"] = float(np.corrcoef(p, v)[0, 1])
            o = np.argsort(-p)
            for q in (0.01, 0.05, 0.2):
                r[f"{m}_top{int(q * 100)}%"] = float(v[o[:max(1, int(len(v) * q))]].mean())
        rows.append(r)
    return pl.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="tardis")
    p.add_argument("--dates", nargs="*", default=[])
    p.add_argument("--horizon", default="5s", choices=[_h(h) for h in HORIZONS_MS])
    p.add_argument("--placement", action="store_true",
                   help="also replay each day's raw book to work out when each filled order was placed (~1 min/day)")
    p.add_argument("--save", default=None, help="write the per-print table to this parquet file")
    p.add_argument("--sample", type=float, default=1.0,
                   help="keep this random share of each day's prints (memory; tables are computed after sampling)")
    p.add_argument("--load", default=None, help="read a table written by --save instead of rebuilding it")
    a = p.parse_args()
    days = [date.fromisoformat(x) for x in a.dates] or processed_days(a.source)
    pl.Config.set_tbl_rows(40).set_tbl_cols(-1).set_tbl_width_chars(220).set_float_precision(3)
    parts = [pl.read_parquet(a.load)] if a.load else []
    if a.load:
        a.placement = "t_place_pess" in parts[0].columns
        days = []
    for d in days:
        pa = None
        if a.placement:
            from src.fast.level_history import day_placements
            print(f"{d}: replaying the raw book for placement times ...")
            pa = day_placements(d, a.source, verbose=False)
        x = maker_prints(d, a.source, placements=pa)
        parts.append(x.sample(fraction=a.sample, seed=0) if a.sample < 1 else x)
    df = pl.concat(parts, how="diagonal_relaxed")
    if a.save:
        df.write_parquet(a.save)
    print(f"{df.height:,} real trade prints on {df['day'].n_unique()} day(s); maker markout at {a.horizon}, ticks, + = maker gained\n")
    for name, t in tables(df, a.horizon).items():
        print(f"--- {name} ---")
        print(t)
    print("\nmaker markout at every horizon (ticks per print):")
    print(df.select([pl.col(f"mo_{_h(h)}").mean().alias(_h(h)) for h in HORIZONS_MS]))
    print("\n=== can pre-trade features pick the good maker fills? (walk-forward) ===")
    print(walk_forward(df, a.horizon))
    if a.placement:
        print("\n=== WHEN AND WHERE WERE THE FILLED ORDERS PLACED? ===")
        print("status of prints: 0 = placement found, 1 = print bigger than our book showed, 2 = our book empty there")
        print(df.group_by("status").len().sort("status"))
        for rule in ("pess", "opt"):
            for name, t in placement_tables(df, a.horizon, rule).items():
                print(f"--- {name} ---")
                print(t)
        print("--- book features at the moment of placing (pess), good vs bad fills ---")
        print(placement_features(df, a.horizon))
        print("\n=== WHICH CONDITIONS AT PLACEMENT MAKE A FILL BAD? (walk-forward, only info known when placing) ===")
        print("best/worst N% = realised maker markout (ticks per fill) of the fills the model rates best / worst")
        wf, imp, bins = placement_model(df, a.horizon)
        print(wf)
        print("--- importance: drop in test correlation when the feature is shuffled ---")
        print(imp)
        print("--- the 3 most important, in quintiles (pooled test days) ---")
        print(bins)


if __name__ == "__main__":
    main()
