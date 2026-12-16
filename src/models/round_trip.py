"""Round trips: what do we earn from buy price to sell price?

Entries: simulated back-of-queue orders (src.fast.simulator, frac 1, rule pess) filled within
--entry-window-s. A filled bid = long at its price; a filled ask = short.

Exit rules, tried for every entry:
  passive   at the entry fill, post the exit at the best opposite price, at the back of its queue
  wait W    still unfilled after W seconds: exit at market
  stop S    a trade S ticks or more against us first: exit at market at that price
PnL = sell price - buy price in ticks, minus fees (maker on passive legs, taker on market exits;
1 bp is about 90 ticks at $90k).

Gradient-boosted trees, walk-forward by day, learn from everything known up to the entry fill which
entries and exit rules end positive.

    python -m src.models.round_trip --source tardis --fills-dir data/fills_pos --dates 2026-01-01"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import PROCESSED_DIR, TICK, raw_root, table_dir
from src.data.loader import event_time
from src.models.maker_fills import PRE, _own_features, book_features

WAITS_S = (1, 5, 30, 120)
STOPS = (0, 10, 50)            # 0 = no stop


@njit(cache=True)
def _exits(e_t, e_long, e_px, tr_t, tr_px, tr_q, tr_sell, b_t, b_bb, b_ba, b_bq, b_aq, waits_ms, stops,
           out_pnl, out_kind, out_ms, front):
    """out[i, w, s]: pnl (ticks, before fees), kind (0 passive fill, 1 market at deadline, 2 stop), time held."""
    nb = b_t.shape[0]
    ntr = tr_t.shape[0]
    wmax = waits_ms[-1]
    k0 = 0
    for i in range(e_t.shape[0]):
        t0 = e_t[i]
        j = np.searchsorted(b_t, t0, side="right") - 1
        if j < 0:
            continue
        lg = e_long[i]
        P = b_ba[j] if lg else b_bb[j]          # exit price: best price on the exit side
        ahead = 0.0 if front else (b_aq[j] if lg else b_bq[j])  # front = upper bound: first in the exit queue
        while k0 < ntr and tr_t[k0] <= t0:
            k0 += 1
        for s in range(stops.shape[0]):
            S = stops[s]
            a = ahead
            done_t = -1
            done_px = 0.0
            kind = 0
            k = k0
            while k < ntr and tr_t[k] <= t0 + wmax:
                p = tr_px[k]
                if lg:
                    if (not tr_sell[k]) and p >= P:  # buyer lifts asks: at our price it eats the queue, above it fills us
                        if p > P:
                            a = -1.0
                        else:
                            a -= tr_q[k]
                        if a < 0:
                            done_t, done_px, kind = tr_t[k], P, 0
                            break
                    if S > 0 and p <= e_px[i] - S:
                        done_t, done_px, kind = tr_t[k], p, 2
                        break
                else:
                    if tr_sell[k] and p <= P:
                        if p < P:
                            a = -1.0
                        else:
                            a -= tr_q[k]
                        if a < 0:
                            done_t, done_px, kind = tr_t[k], P, 0
                            break
                    if S > 0 and p >= e_px[i] + S:
                        done_t, done_px, kind = tr_t[k], p, 2
                        break
                k += 1
            for w in range(waits_ms.shape[0]):
                W = waits_ms[w]
                if done_t >= 0 and done_t <= t0 + W:
                    px, kd, held = done_px, kind, done_t - t0
                else:
                    jj = np.searchsorted(b_t, t0 + W, side="right") - 1
                    if jj >= nb - 1 and b_t[nb - 1] < t0 + W:
                        out_kind[i, w, s] = -1     # day ended
                        continue
                    px = b_bb[jj] if lg else b_ba[jj]
                    kd, held = 1, W
                out_pnl[i, w, s] = (px - e_px[i]) if lg else (e_px[i] - px)
                out_kind[i, w, s] = kd
                out_ms[i, w, s] = held


def round_trips(d: date, source: str, fills_dir: Path, entry_window_s: int = 5, sample: float = 1.0,
                processed_root: Path = PROCESSED_DIR, maker_bps: float = 0.0, taker_bps: float = 0.0,
                exit_front: bool = False) -> pl.DataFrame:
    """exit_front=True: our exit order is first in its queue (an upper bound)."""
    o = pl.read_parquet(Path(fills_dir) / source / f"orders_{d:%Y-%m-%d}.parquet")
    if "frac" in o.columns:
        o = o.filter(pl.col("frac") == 1.0)
    o = o.filter(pl.col("valid") & pl.col("fill_ms_pess").is_not_null()
                 & (pl.col("fill_ms_pess") <= entry_window_s * 1000))
    if sample < 1:
        o = o.sample(fraction=sample, seed=0)
    e = (o.select(pl.col("is_bid").alias("long"), (pl.col("price") / TICK).round().alias("e_px"),
                  (pl.col("t0") + pl.col("fill_ms_pess")).alias("ts"), "t0")
          .sort("ts"))
    ev = pl.read_parquet(processed_root / source / f"book_{d:%Y-%m-%d}.parquet").sort("ts")
    tr = (event_time(pl.scan_parquet(table_dir("trades", root=raw_root(source)) / f"{d:%Y-%m-%d}.parquet"))
          .select("ts", "price", "quantity", "buyer_maker").collect().sort("ts"))
    nw, ns = len(WAITS_S), len(STOPS)
    n = e.height
    pnl = np.zeros((n, nw, ns))
    kind = np.full((n, nw, ns), -1, np.int8)
    held = np.zeros((n, nw, ns), np.int64)
    _exits(e["ts"].to_numpy().astype(np.int64), e["long"].to_numpy(), e["e_px"].to_numpy().astype(np.float64),
           tr["ts"].to_numpy().astype(np.int64), np.round(tr["price"].to_numpy() / TICK), tr["quantity"].to_numpy(),
           tr["buyer_maker"].to_numpy(), ev["ts"].to_numpy().astype(np.int64),
           np.round(ev["best_bid"].to_numpy() / TICK), np.round(ev["best_ask"].to_numpy() / TICK),
           ev["bid_qty"].to_numpy(), ev["ask_qty"].to_numpy(),
           np.array([w * 1000 for w in WAITS_S], np.int64), np.array(STOPS, np.float64), pnl, kind, held, exit_front)
    px_ticks = e["e_px"].to_numpy()
    bp_tick = px_ticks * 1e-4          # 1 bp of price, in ticks
    cols = {}
    for w, W in enumerate(WAITS_S):
        for s, S in enumerate(STOPS):
            k = kind[:, w, s]
            fee = maker_bps * bp_tick + np.where(k == 0, maker_bps, taker_bps) * bp_tick
            v = pnl[:, w, s] - fee
            v[k < 0] = np.nan
            name = f"w{W}s" + (f"_stop{S}" if S else "")
            cols[f"pnl_{name}"] = v
            cols[f"passive_{name}"] = (k == 0)
            cols[f"held_ms_{name}"] = held[:, w, s]
    e = e.with_columns([pl.Series(c, x) for c, x in cols.items()]).with_columns(pl.col("^pnl_.*$").fill_nan(None))
    e = e.with_columns(pl.col("long").alias("maker_bid"))
    e = _own_features(e, book_features(ev), "ts")   # everything known up to the entry fill, signed for our side
    return e.with_columns(pl.lit(d).alias("day"))


def rule_names() -> list[str]:
    return [f"w{W}s" + (f"_stop{S}" if S else "") for W in WAITS_S for S in STOPS]


def summary(df: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for r in rule_names():
        v = df[f"pnl_{r}"].drop_nulls().to_numpy()
        rows.append({"exit_rule": r, "round_trips": len(v), "mean_ticks": v.mean(), "median": float(np.median(v)),
                     "share_win": float((v > 0).mean()), "avg_win": float(v[v > 0].mean()) if (v > 0).any() else 0.0,
                     "avg_loss": float(v[v < 0].mean()) if (v < 0).any() else 0.0,
                     "passive_exit": float(df[f"passive_{r}"].mean()),
                     "avg_held_s": float(df[f"held_ms_{r}"].mean() / 1000)})
    return pl.DataFrame(rows)


def walk_forward(df: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    """Per exit rule: trees on features known up to the entry fill -> round-trip pnl, and the realised pnl
    of the entries rated best. Also 'best rule per entry': the rule with the highest prediction."""
    rules = rule_names()
    d = df.drop_nulls([f"pnl_{r}" for r in rules]).sort("ts")
    days = sorted(d["day"].unique().to_list())
    splits = ([(d.filter(pl.col("day") < x), d.filter(pl.col("day") == x), str(x)) for x in days[1:]]
              if len(days) > 1 else
              [(d.head(int(d.height * 0.7)), d.tail(d.height - int(d.height * 0.7)), f"{days[0]} (70/30)")])
    rows = []
    for tr, te, name in splits:
        if tr.height > 1_000_000:
            tr = tr.sample(1_000_000, seed=seed)
        Xtr = tr.select(PRE).fill_null(0.0).fill_nan(0.0).to_numpy()
        Xte = te.select(PRE).fill_null(0.0).fill_nan(0.0).to_numpy()
        P = np.zeros((te.height, len(rules)))
        V = np.zeros((te.height, len(rules)))
        for j, r in enumerate(rules):
            g = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=500,
                                              early_stopping=True, validation_fraction=0.1, random_state=seed)
            P[:, j] = g.fit(Xtr, tr[f"pnl_{r}"].to_numpy()).predict(Xte)
            V[:, j] = te[f"pnl_{r}"].to_numpy()
        for j, r in enumerate(rules):
            o = np.argsort(-P[:, j])
            n = len(o)
            rows.append({"test_day": name, "exit_rule": r, "all": V[:, j].mean(),
                         "corr": float(np.corrcoef(P[:, j], V[:, j])[0, 1]),
                         "top1%": V[o[:max(1, n // 100)], j].mean(), "top5%": V[o[:n // 20], j].mean(),
                         "top20%": V[o[:n // 5], j].mean(), "pred>0_share": float((P[:, j] > 0).mean()),
                         "pred>0_mean": V[P[:, j] > 0, j].mean() if (P[:, j] > 0).any() else np.nan})
        best = P.argmax(1)
        vb = V[np.arange(len(best)), best]
        pb = P.max(1)
        o = np.argsort(-pb)
        n = len(o)
        rows.append({"test_day": name, "exit_rule": "best rule per entry", "all": vb.mean(),
                     "corr": float(np.corrcoef(pb, vb)[0, 1]), "top1%": vb[o[:max(1, n // 100)]].mean(),
                     "top5%": vb[o[:n // 20]].mean(), "top20%": vb[o[:n // 5]].mean(),
                     "pred>0_share": float((pb > 0).mean()), "pred>0_mean": vb[pb > 0].mean() if (pb > 0).any() else np.nan})
    return pl.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="tardis")
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--fills-dir", type=Path, default=Path("data/fills_pos"))
    p.add_argument("--entry-window-s", type=int, default=5)
    p.add_argument("--sample", type=float, default=0.2, help="share of filled entries to keep")
    p.add_argument("--maker-bps", type=float, default=0.0)
    p.add_argument("--taker-bps", type=float, default=0.0)
    p.add_argument("--exit-front", action="store_true", help="upper bound: our exit order is first in its queue")
    a = p.parse_args()
    pl.Config.set_tbl_rows(60).set_tbl_cols(-1).set_tbl_width_chars(220).set_float_precision(2)
    df = pl.concat([round_trips(date.fromisoformat(x), a.source, a.fills_dir, a.entry_window_s, a.sample,
                                maker_bps=a.maker_bps, taker_bps=a.taker_bps, exit_front=a.exit_front)
                    for x in a.dates], how="diagonal_relaxed")
    print(f"{df.height:,} round trips (entries filled within {a.entry_window_s} s, back of queue, pess); "
          f"exit queue: {'FRONT (upper bound)' if a.exit_front else 'back (pess)'}; fees maker {a.maker_bps} bps, taker {a.taker_bps} bps; pnl in ticks of $0.10 per round trip\n")
    print("=== every entry, by exit rule (no model) ===")
    print(summary(df))
    print("\n=== walk-forward: entries/exit the model rates best (features known up to the entry fill) ===")
    print(walk_forward(df))


if __name__ == "__main__":
    main()
