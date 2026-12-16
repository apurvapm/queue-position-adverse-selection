"""Do other venues move first? Lead-lag between Binance futures and other BTC markets.

All prices sit on one clock, Tardis's local receive time (raw_tardis trades for Binance futures,
data/raw_venues for the rest). Last trade price every 100 ms; moves are in Binance futures ticks ($0.10),
converted from each venue's relative move so USD and USDT venues compare.

Part 1: predict the futures move over 100 ms / 500 ms / 1 s / 5 s from its own past moves and flow,
then add each venue's past moves and its gap to futures vs the usual 5-minute gap. Gradient-boosted
trees; AUC for direction, correlation for size.
Part 2: for real maker fills (src.models.reversal entries), do the other venues' moves just before the
fill tell which fills reverse? Same labels as reversal.py.

    python -m src.models.lead_lag --dates 2026-01-01 2026-09-01"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from src.config import TICK, raw_root, table_dir
from src.data.tardis_venues import VENUES_DIR

STEP = 100
PAST = (100, 250, 500, 1_000, 5_000)
FUT = (100, 500, 1_000, 5_000)
GAP_WIN = 300_000


def _last_price_grid(t: np.ndarray, px: np.ndarray, grid: np.ndarray) -> np.ndarray:
    j = np.searchsorted(t, grid, side="right") - 1
    out = px[np.clip(j, 0, len(px) - 1)].astype(float)
    out[j < 0] = np.nan
    return out


def _flow_grid(t, signed, grid, w):
    c = np.concatenate(([0.0], np.cumsum(signed)))
    hi = np.searchsorted(t, grid, side="right")
    lo = np.searchsorted(t, grid - w, side="right")
    return c[hi] - c[lo]


def venue_names(d: date, root: Path = VENUES_DIR) -> list[str]:
    # binance-futures in raw_venues is our own venue, already used as "bf"
    return sorted(p.parent.name for p in Path(root).glob(f"*/{d:%Y-%m-%d}.parquet") if p.parent.name != "binance-futures")


def grid_table(d: date, source: str = "tardis", root: Path = VENUES_DIR) -> pl.DataFrame:
    bf = (pl.scan_parquet(table_dir("trades", root=raw_root(source)) / f"{d:%Y-%m-%d}.parquet")
            .select(pl.col("timestamp_ms").alias("t"), "price", "quantity", "buyer_maker").collect().sort("t"))
    t0 = int(bf["t"].min()) // 1000 * 1000 + 60_000
    t1 = int(bf["t"].max()) - 10_000
    grid = np.arange(t0, t1, STEP, dtype=np.int64)
    bpx = _last_price_grid(bf["t"].to_numpy(), bf["price"].to_numpy(), grid)
    ref = np.nanmedian(bpx)
    cols = {"t": grid}

    def moves(prefix, px):                        # px already in futures ticks
        for w in PAST:
            k = w // STEP
            cols[f"{prefix}_ret_{w}ms"] = px - np.r_[np.full(k, np.nan), px[:-k]]

    btick = bpx / TICK
    moves("bf", btick)
    sgn = np.where(bf["buyer_maker"].to_numpy(), -1.0, 1.0) * bf["quantity"].to_numpy()
    cols["bf_flow_1s"] = _flow_grid(bf["t"].to_numpy(), sgn, grid, 1_000)
    for w in FUT:
        k = w // STEP
        cols[f"fut_{w}ms"] = np.r_[btick[k:], np.full(k, np.nan)] - btick
    for v in venue_names(d, root):
        o = pl.read_parquet(Path(root) / v / f"{d:%Y-%m-%d}.parquet").sort("local_ms")
        opx = _last_price_grid(o["local_ms"].to_numpy(), o["price"].to_numpy(), grid)
        otick = opx / np.nanmedian(opx) * ref / TICK      # relative move expressed in futures ticks
        moves(v, otick)
        gap = otick - btick
        k = GAP_WIN // STEP
        g = pl.Series(gap).fill_nan(None).rolling_median(k, min_samples=k // 10).to_numpy()
        cols[f"{v}_gap"] = gap - np.r_[np.nan, g[:-1]]      # vs the usual gap, as of the previous step
        osgn = np.where(o["buy"].to_numpy(), 1.0, -1.0) * o["amount"].to_numpy() * np.nanmedian(opx) / ref
        cols[f"{v}_flow_1s"] = _flow_grid(o["local_ms"].to_numpy(), osgn, grid, 1_000)
    return pl.DataFrame(cols).with_columns(pl.lit(d).alias("day")).fill_nan(None)


def lag_profile(df: pl.DataFrame) -> pl.DataFrame:
    """corr(venue's last 100 ms move, futures move over the next 100 ms .. 5 s), and futures' own: who moves first."""
    rows = []
    srcs = ["bf"] + [c[:-len("_ret_100ms")] for c in df.columns if c.endswith("_ret_100ms") and not c.startswith("bf")]
    for s in srcs:
        r = {"source (last 100 ms move)": s}
        for w in FUT:
            x, y = df[f"{s}_ret_100ms"].to_numpy(), df[f"fut_{w}ms"].to_numpy()
            m = np.isfinite(x) & np.isfinite(y) & (x != 0)
            r[f"corr_next_{w}ms"] = float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 100 else np.nan
        x = df[f"{s}_ret_100ms"].to_numpy()
        r["share_steps_moving"] = float(np.nanmean(x != 0))
        rows.append(r)
    return pl.DataFrame(rows)


def predict(df: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    own = [c for c in df.columns if c.startswith("bf_")]
    other = [c for c in df.columns if not c.startswith(("bf_", "fut_", "t", "day"))]
    days = sorted(df["day"].unique().to_list())
    rows = []
    # 2 days: each tested on the other; more days: walk-forward (train on all earlier days)
    tests = [(te, [x for x in days if x != te]) for te in days] if len(days) == 2 else \
            [(te, [x for x in days if x < te]) for te in days[1:]]
    for te_day, tr_days in tests:
        tr = df.filter(pl.col("day").is_in(tr_days))
        te = df.filter(pl.col("day") == te_day)
        if tr.height > 400_000:
            tr = tr.sample(400_000, seed=seed)
        for name, cols in (("own", own), ("own + other venues", own + other)):
            X1 = tr.select(cols).fill_null(0).to_numpy()
            X2 = te.select(cols).fill_null(0).to_numpy()
            for w in FUT:
                y1, y2 = tr[f"fut_{w}ms"].to_numpy(), te[f"fut_{w}ms"].to_numpy()
                m1, m2 = np.isfinite(y1) & (y1 != 0), np.isfinite(y2) & (y2 != 0)
                c = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, min_samples_leaf=300,
                                                   random_state=seed).fit(X1[m1], y1[m1] > 0)
                p = c.predict_proba(X2[m2])[:, 1]
                r = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=300,
                                                  random_state=seed).fit(X1[np.isfinite(y1)], y1[np.isfinite(y1)])
                f2 = np.isfinite(y2)
                pr = r.predict(X2[f2])
                o = np.argsort(-np.abs(pr))
                k = max(1, len(o) // 100)
                top = o[:k]
                rows.append({"test_day": str(te_day), "features": name, "horizon": f"{w}ms",
                             "moving_share": float(m2.mean()), "dir_auc": float(roc_auc_score(y2[m2] > 0, p)),
                             "size_corr": float(np.corrcoef(pr, y2[f2])[0, 1]),
                             "top1%_|pred|": float(np.abs(pr[top]).mean()),
                             "top1%_realised_in_pred_dir": float((np.sign(pr[top]) * y2[f2][top]).mean())})
    return pl.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dates", nargs="*", default=[])
    p.add_argument("--source", default="tardis")
    p.add_argument("--keep-every", type=int, default=5, help="keep every Nth 100 ms step for the models (memory)")
    a = p.parse_args()
    pl.Config.set_tbl_rows(200).set_tbl_cols(-1).set_tbl_width_chars(240).set_float_precision(3)
    days = [date.fromisoformat(x) for x in a.dates] or sorted(
        date.fromisoformat(q.stem) for q in (VENUES_DIR / "binance").glob("*.parquet"))
    parts, profiles = [], []
    for d in days:
        g = grid_table(d, a.source)
        profiles.append(lag_profile(g).with_columns(pl.lit(d).alias("day")))
        parts.append(g.gather_every(a.keep_every).with_columns(pl.col(pl.Float64).cast(pl.Float32)))
        print(f"  {d}: {g.height:,} steps", flush=True)
    df = pl.concat(parts, how="diagonal_relaxed")
    print(f"venues: {[c[:-4] for c in df.columns if c.endswith('_gap')]}\n")
    print("=== who moves first: corr(last 100 ms move, Binance-futures move over the next ...), per day ===")
    prof = pl.concat(profiles, how="diagonal_relaxed")
    print(prof)
    print("\n=== averaged over days ===")
    print(prof.group_by("source (last 100 ms move)", maintain_order=True).agg(pl.exclude("day").mean()))
    print("\n=== predicting Binance-futures moves (ticks), walk-forward ===")
    pr = predict(df)
    print(pr)
    print("\n=== averaged over test days ===")
    print(pr.group_by("features", "horizon", maintain_order=True).agg(pl.exclude("test_day", "features", "horizon").mean()))


if __name__ == "__main__":
    main()
