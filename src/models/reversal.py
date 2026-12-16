"""After a maker gets filled, does the price come back? And can we tell when?

Entries are real maker fills, so this runs on every processed day: a sample of prints at the first level
hit by each aggressive order. The maker's position is ours: long at the bid after a sell hits it.

Labels from later trades (pess: our 1-tick-better exit fills only when a trade goes through it):
  rev_{T}   a trade through entry + 1 tick (for a long) within T = 1 s, 5 s, 30 s, 5 min, 30 min
  rt_*      round trip in ticks: sell posted at entry + 1 tick, held up to 30 min, optional 50-tick stop,
            else market exit at the last trade price

Features at entry, signed for our side: the second-scale book and flow features, plus returns over
10 s - 60 min, realised volatility (1 / 5 / 60 min), position in the 15 / 60 min range, distance from the
60 min mean, relative volume, flow imbalance (1 / 5 / 15 min), 10-tick jumps in 5 min, hour of day.

Gradient-boosted trees predict each label, walk-forward by day. Reported: AUC, and the round-trip
pnl of the entries the model rates most likely to come back.

    python -m src.models.reversal --source tardis --sample 0.05
    python -m src.models.reversal --source tardis --dates 2026-01-01 2026-09-01"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.backtest.signal import _range_extreme
from src.config import PROCESSED_DIR, TICK, raw_root, table_dir
from src.data.loader import event_time
from src.features.dataset import processed_days, trailing_sum
from src.models.maker_fills import PRE, _own_features, book_features

REV_MS = (1_000, 5_000, 30_000, 300_000, 1_800_000)
CAP_MS = 1_800_000
STOP = 50
MIN = 60_000
LONG = ("ret_10s", "ret_1m", "ret_5m", "ret_15m", "ret_60m", "rv_1m", "rv_5m", "rv_60m", "range_pos_15m",
        "range_pos_60m", "dev_mean_60m", "vol_1m_rel", "vol_15m_rel", "flow_1m", "flow_5m", "flow_15m",
        "jumps_5m", "hour")
FEATURES = (*PRE, *LONG)


def _lab(ms: int) -> str:
    return f"{ms // 60_000}m" if ms >= 60_000 else f"{ms // 1000}s"


def long_features(ev: pl.DataFrame) -> pl.DataFrame:
    """Minutes-to-hour features per processed book row (unsigned: + = price up / buying)."""
    ts = ev["ts"].to_numpy()
    mid = ev["mid_price"].to_numpy() / TICK
    n = len(ts)
    idx = np.arange(n)

    def back(w):                                   # row index at or before ts - w
        return np.maximum(np.searchsorted(ts, ts - w, side="right") - 1, 0)

    out = {"ts": ts}
    for w, name in ((10_000, "ret_10s"), (MIN, "ret_1m"), (5 * MIN, "ret_5m"), (15 * MIN, "ret_15m"), (60 * MIN, "ret_60m")):
        out[name] = mid - mid[back(w)]
    # realised volatility from 1 s returns (ticks): sqrt of the trailing sum of squares
    r1 = mid - mid[back(1_000)]
    sec = np.r_[True, (ts[1:] // 1000) != (ts[:-1] // 1000)]       # one sample per second
    sq = np.where(sec, r1 ** 2, 0.0)
    for w, name in ((MIN, "rv_1m"), (5 * MIN, "rv_5m"), (60 * MIN, "rv_60m")):
        out[name] = np.sqrt(trailing_sum(ts, sq, w))
    for w, name in ((15 * MIN, "range_pos_15m"), (60 * MIN, "range_pos_60m")):
        lo = np.searchsorted(ts, ts - w, side="right")
        hi = idx + 1
        mx, mn = _range_extreme(mid, lo, hi, np.maximum), _range_extreme(mid, lo, hi, np.minimum)
        out[name] = np.where(mx > mn, (mid - mn) / np.maximum(mx - mn, 1e-9), 0.5)   # 0 = at the low, 1 = at the high
    c = trailing_sum(ts, mid, 60 * MIN)
    cnt = trailing_sum(ts, np.ones(n), 60 * MIN)
    out["dev_mean_60m"] = mid - c / cnt
    b, s = ev["buy_volume"].to_numpy(), ev["sell_volume"].to_numpy()
    v60 = trailing_sum(ts, b + s, 60 * MIN) / 60 + 1e-9
    out["vol_1m_rel"] = trailing_sum(ts, b + s, MIN) / v60
    out["vol_15m_rel"] = trailing_sum(ts, b + s, 15 * MIN) / 15 / v60
    for w, name in ((MIN, "flow_1m"), (5 * MIN, "flow_5m"), (15 * MIN, "flow_15m")):
        bb, ss = trailing_sum(ts, b, w), trailing_sum(ts, s, w)
        out[name] = np.where(bb + ss > 0, (bb - ss) / np.maximum(bb + ss, 1e-12), 0.0)
    jump = (np.abs(np.diff(mid, prepend=mid[0])) >= 10).astype(float)
    out["jumps_5m"] = trailing_sum(ts, jump, 5 * MIN)
    out["hour"] = (ts // 3_600_000 % 24).astype(float)
    return pl.DataFrame(out)


SIGNED = ("ret_10s", "ret_1m", "ret_5m", "ret_15m", "ret_60m", "range_pos_15m", "range_pos_60m", "dev_mean_60m",
          "flow_1m", "flow_5m", "flow_15m")


@njit(cache=True)
def _labels(et, el, ep, tt, tp, ts_, rev_ms, cap, stop, out_rev, out_rt, out_rt_stop):
    k = 0
    n = et.shape[0]
    for i in range(n):
        while k < tt.shape[0] and tt[k] <= et[i]:
            k += 1
        tgt = ep[i] + 1 if el[i] else ep[i] - 1
        first = -1
        stopped = False
        last = ep[i]
        for j in range(k, tt.shape[0]):
            if tt[j] > et[i] + cap:
                break
            p = tp[j]
            last = p
            hit = ((not ts_[j]) and p > tgt) if el[i] else (ts_[j] and p < tgt)
            adv = (ep[i] - p) if el[i] else (p - ep[i])
            if (not stopped) and adv >= stop and first < 0:
                stopped = True
                out_rt_stop[i] = -adv
            if hit:
                first = tt[j]
                break
        for r in range(rev_ms.shape[0]):
            out_rev[i, r] = 1 if (first >= 0 and first - et[i] <= rev_ms[r]) else 0
        if first >= 0:
            out_rt[i] = 1.0
        else:
            out_rt[i] = (last - ep[i]) if el[i] else (ep[i] - last)
        if not stopped:
            out_rt_stop[i] = out_rt[i]


def day_table(d: date, source: str, sample: float = 0.05, processed_root: Path = PROCESSED_DIR, seed: int = 0) -> pl.DataFrame:
    ev = pl.read_parquet(processed_root / source / f"book_{d:%Y-%m-%d}.parquet").sort("ts")
    tr = (event_time(pl.scan_parquet(table_dir("trades", root=raw_root(source)) / f"{d:%Y-%m-%d}.parquet"))
          .select("ts", "price", "quantity", "buyer_maker").collect().sort("ts"))
    tr = tr.filter((pl.col("ts") >= ev["ts"][0]) & (pl.col("ts") <= ev["ts"][-1]))
    # entries: the first level hit by each aggressive order
    e = (tr.group_by("ts", "buyer_maker", maintain_order=True)
           .agg(pl.col("price").max().alias("pmax"), pl.col("price").min().alias("pmin"),
                pl.col("quantity").sum().alias("taker_qty"))
           .rename({"buyer_maker": "long"})
           .with_columns(pl.when(pl.col("long")).then(pl.col("pmax")).otherwise(pl.col("pmin")).alias("price"))
           .drop("pmax", "pmin")
           .filter(pl.col("ts") <= ev["ts"][-1] - CAP_MS))  # needs 30 min left in the day
    e = e.sample(fraction=sample, seed=seed).sort("ts") if sample < 1 else e
    nr = len(REV_MS)
    rev = np.zeros((e.height, nr), np.int8)
    rt = np.zeros(e.height)
    rts = np.zeros(e.height)
    _labels(e["ts"].to_numpy().astype(np.int64), e["long"].to_numpy(), np.round(e["price"].to_numpy() / TICK),
            tr["ts"].to_numpy().astype(np.int64), np.round(tr["price"].to_numpy() / TICK), tr["buyer_maker"].to_numpy(),
            np.array(REV_MS, np.int64), CAP_MS, float(STOP), rev, rt, rts)
    e = e.with_columns(*[pl.Series(f"rev_{_lab(m)}", rev[:, r].astype(bool)) for r, m in enumerate(REV_MS)],
                       pl.Series("rt_hold30m", rt), pl.Series(f"rt_hold30m_stop{STOP}", rts),
                       pl.col("long").alias("maker_bid"))
    e = _own_features(e, book_features(ev), "ts")
    lf = long_features(ev).with_columns((pl.col("ts") + 1).alias("t_feat")).drop("ts").sort("t_feat")
    e = e.join_asof(lf, left_on="ts", right_on="t_feat", strategy="backward")
    s = pl.when(pl.col("long")).then(1.0).otherwise(-1.0)
    e = e.with_columns([(s * pl.col(c)).alias(c) for c in SIGNED if c not in ("range_pos_15m", "range_pos_60m")] +
                       [pl.when(pl.col("long")).then(pl.col(c)).otherwise(1 - pl.col(c)).alias(c)
                        for c in ("range_pos_15m", "range_pos_60m")])
    keep = ["ts", "long", "price", "taker_qty", *[f"rev_{_lab(m)}" for m in REV_MS], "rt_hold30m",
            f"rt_hold30m_stop{STOP}", *FEATURES]
    return e.select(keep).with_columns(pl.col(pl.Float64).exclude("price", "taker_qty").cast(pl.Float32),
                                       pl.lit(d).alias("day"))


def walk_forward(df: pl.DataFrame, feature_sets: dict[str, tuple] | None = None, seed: int = 0) -> pl.DataFrame:
    feature_sets = feature_sets or {"seconds only": PRE, "seconds + minutes": FEATURES}
    days = sorted(df["day"].unique().to_list())
    splits = ([(df.filter(pl.col("day") < x), df.filter(pl.col("day") == x), str(x)) for x in days[1:]]
              if len(days) > 1 else
              [(df.head(int(df.height * 0.7)), df.tail(df.height - int(df.height * 0.7)), f"{days[0]} (70/30)")])
    rows = []
    for tr, te, name in splits:
        if tr.height > 1_000_000:
            tr = tr.sample(1_000_000, seed=seed)
        for fs, cols in feature_sets.items():
            Xtr = tr.select(cols).fill_null(0.0).fill_nan(0.0).to_numpy()
            Xte = te.select(cols).fill_null(0.0).fill_nan(0.0).to_numpy()
            for m in REV_MS:
                y = f"rev_{_lab(m)}"
                ytr, yte = tr[y].to_numpy(), te[y].to_numpy()
                if ytr.min() == ytr.max() or yte.min() == yte.max():
                    continue
                g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=500,
                                                   early_stopping=True, validation_fraction=0.1, random_state=seed)
                p = g.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
                o = np.argsort(-p)
                k = len(o) // 5
                rt, rts = te["rt_hold30m"].to_numpy(), te[f"rt_hold30m_stop{STOP}"].to_numpy()
                rows.append({"test_day": name, "features": fs, "label": y, "base_rate": float(yte.mean()),
                             "auc": float(roc_auc_score(yte, p)), "rate_top20%": float(yte[o[:k]].mean()),
                             "rate_bottom20%": float(yte[o[-k:]].mean()),
                             "rt_all": float(rt.mean()), "rt_top20%": float(rt[o[:k]].mean()),
                             f"rt_stop{STOP}_top20%": float(rts[o[:k]].mean()),
                             "rt_top5%": float(rt[o[:len(o) // 20]].mean())})
    return pl.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="tardis")
    p.add_argument("--dates", nargs="*", default=[])
    p.add_argument("--sample", type=float, default=0.05, help="share of aggressive orders used as entries, per day")
    p.add_argument("--save", default=None)
    a = p.parse_args()
    days = [date.fromisoformat(x) for x in a.dates] or processed_days(a.source)
    pl.Config.set_tbl_rows(200).set_tbl_cols(-1).set_tbl_width_chars(240).set_float_precision(3)
    df = pl.concat([day_table(d, a.source, a.sample) for d in days], how="diagonal_relaxed")
    if a.save:
        df.write_parquet(a.save)
    print(f"{df.height:,} entries (real maker fills at the first level hit) on {df['day'].n_unique()} days\n")
    print("=== how often the price comes back through entry + 1 tick, and round trips (ticks) ===")
    print(df.group_by("day").agg(pl.len().alias("entries"), *[pl.col(f"rev_{_lab(m)}").mean() for m in REV_MS],
                                 pl.col("rt_hold30m").mean(), pl.col(f"rt_hold30m_stop{STOP}").mean()).sort("day"))
    print("\n=== walk-forward GBT: can we tell in advance which fills reverse? ===")
    wf = walk_forward(df)
    print(wf)
    print("\n=== averaged over test days ===")
    print(wf.group_by("features", "label", maintain_order=True).agg(pl.exclude("test_day", "features", "label").mean()))


if __name__ == "__main__":
    main()
