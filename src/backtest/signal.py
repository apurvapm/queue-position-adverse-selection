"""Model signals for the backtest, refitted walk-forward (only days before the test day).

1. z: linear model of the next-second mid move (OFI, imbalances, trade imbalance), divided by the
   std of its training predictions, so "z >= 0.5" means the same on every day.
2. sweep risk: logistic classifiers for "best bid drops >= SWEEP_TICKS within 1 s" (bad for our bid)
   and the mirror for the ask. r = predicted probability / training base rate (2 = twice as likely as usual).
   Extra features: trade intensity, realised volatility, recent sweeps, depth behind the touch.

Training rows are 1-second samples of earlier days; predictions are made for every 100 ms row of the
test day from data up to that row. The first day has no history, so z = 0 there."""
from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from src.config import PROCESSED_DIR, TICK
from src.features.dataset import FEATURES, build_day, processed_days
from src.models.baselines import Linear
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

TARGET = "dmid_1s"
SWEEP_TICKS = 10  # $1.00, about 3% of seconds on a quiet day
SWEEP_MS = 1_000
SWEEP_EXTRA = ("n_trades_1s", "log_vol_1s", "rv_5s", "rv_30s", "sweeps_30s", "time_since_sweep",
               "log_bid_q", "log_ask_q", "log_bid_behind", "log_ask_behind")


def _range_extreme(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, fn) -> np.ndarray:
    """fn (np.minimum / np.maximum) over x[lo[i]:hi[i]] for each i (hi exclusive), via a sparse table."""
    n = len(x)
    table = [x]
    k = 1
    while (1 << k) <= n:
        p = table[-1]
        h = 1 << (k - 1)
        table.append(fn(p[:n - (1 << k) + 1], p[h:h + n - (1 << k) + 1]))
        k += 1
    length = np.maximum(hi - lo, 1)
    lev = np.floor(np.log2(length)).astype(int)
    out = np.empty(len(lo))
    for L in np.unique(lev):
        m = lev == L
        out[m] = fn(table[L][lo[m]], table[L][hi[m] - (1 << L)])
    return out


def sweep_frame(events: pl.DataFrame, ds: pl.DataFrame) -> pl.DataFrame:
    """Sweep features (known at t) and labels (next SWEEP_MS) for every processed row of `ds` = build_day(events)."""
    ev = events.sort("ts")
    ts = ev["ts"].to_numpy()
    bb, ba = ev["best_bid"].to_numpy(), ev["best_ask"].to_numpy()
    mid = ev["mid_price"].to_numpy()
    n = len(ts)
    idx = np.arange(n)

    def trailing(x, w):
        c = np.concatenate(([0.0], np.cumsum(x)))
        lo = np.searchsorted(ts, ts - w, side="right")
        return c[idx + 1] - c[lo]

    dmid = np.abs(np.diff(mid, prepend=mid[0])) / TICK
    jump = (dmid >= SWEEP_TICKS).astype(float)
    last = np.where(jump > 0, ts, -1)
    last = np.maximum.accumulate(last)
    since = np.where(last >= 0, (ts - last) / 1000.0, 3600.0)
    vol = (ev["buy_volume"] + ev["sell_volume"]).to_numpy()
    bq, aq = ev["bid_qty"].to_numpy(), ev["ask_qty"].to_numpy()
    feats = {
        "n_trades_1s": trailing(ev["n_trades"].to_numpy().astype(float), 1000),
        "log_vol_1s": np.log1p(trailing(vol, 1000)),
        "rv_5s": trailing(dmid, 5000), "rv_30s": trailing(dmid, 30000),
        "sweeps_30s": trailing(jump, 30000), "time_since_sweep": np.log1p(np.minimum(since, 3600.0)),
        "log_bid_q": np.log1p(bq), "log_ask_q": np.log1p(aq),
        "log_bid_behind": np.log1p(np.maximum(ev["bid_depth_5"].to_numpy() - bq, 0)),
        "log_ask_behind": np.log1p(np.maximum(ev["ask_depth_5"].to_numpy() - aq, 0)),
    }
    hi = np.searchsorted(ts, ts + SWEEP_MS, side="right")        # rows in (t, t + 1 s]
    has = hi > idx + 1
    lo = np.minimum(idx + 1, n - 1)
    hi2 = np.maximum(hi, lo + 1)
    fmin = _range_extreme(bb, lo, hi2, np.minimum)
    fmax = _range_extreme(ba, lo, hi2, np.maximum)
    down = np.where(has, (bb - fmin) / TICK >= SWEEP_TICKS - 1e-9, False)
    up = np.where(has, (fmax - ba) / TICK >= SWEEP_TICKS - 1e-9, False)
    end = ts + SWEEP_MS > ts[-1]
    out = ds.select("ts", *FEATURES).with_columns(**{k: v for k, v in feats.items()})
    keep = pl.Series(~end)
    return out.with_columns(
        pl.when(keep).then(pl.Series(down.astype(bool))).otherwise(None).alias("sweep_down"),
        pl.when(keep).then(pl.Series(up.astype(bool))).otherwise(None).alias("sweep_up"))


SWEEP_FEATURES = (*FEATURES, *SWEEP_EXTRA)


class SweepModel:
    """Two logistic regressions (down / up sweep) on standardised features."""

    def fit(self, df: pl.DataFrame) -> "SweepModel":
        d = df.drop_nulls(["sweep_down", "sweep_up"])
        X = d.select(SWEEP_FEATURES).fill_null(0.0).fill_nan(0.0).to_numpy()
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd
        self.models, self.base = {}, {}
        for side in ("sweep_down", "sweep_up"):
            y = d[side].to_numpy()
            self.base[side] = float(y.mean()) or 1e-6
            self.models[side] = LogisticRegression(max_iter=500).fit(Z, y)
        return self

    def risk(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        X = df.select(SWEEP_FEATURES).fill_null(0.0).fill_nan(0.0).to_numpy()
        Z = (X - self.mu) / self.sd
        return {s: self.models[s].predict_proba(Z)[:, 1] / self.base[s] for s in self.models}


class SignalMaker:
    def __init__(self, source: str = "tardis", root=PROCESSED_DIR, every_ms: int = 1_000):
        self.source, self.root, self.every_ms = source, root, every_ms
        self.days = processed_days(source, root)
        self._samples: dict[date, pl.DataFrame] = {}

    def _book(self, d: date) -> pl.DataFrame:
        """build_day features + targets + sweep features/labels, one row per processed book row."""
        ev = pl.read_parquet(self.root / self.source / f"book_{d:%Y-%m-%d}.parquet")
        ds = build_day(ev)
        sw = sweep_frame(ev, ds)
        return sw.with_columns(ds[TARGET])

    def samples(self, d: date) -> pl.DataFrame:
        if d not in self._samples:
            ds = self._book(d)
            e = self.every_ms
            ds = ds.filter((pl.col("ts") // e) != (pl.col("ts") // e).shift(1).fill_null(-1))
            self._samples[d] = ds
        return self._samples[d]

    def fit(self, d: date) -> tuple[Linear | None, float, int]:
        past = [x for x in self.days if x < d]
        if not past:
            return None, 1.0, 0
        tr = pl.concat([self.samples(x) for x in past])
        lt = tr.drop_nulls([TARGET, *FEATURES])
        X, y = lt.select(FEATURES).to_numpy(), lt[TARGET].to_numpy()
        lin = Linear(FEATURES).fit(X, y)
        sd = float(np.std(lin.predict(X))) or 1.0
        self.sweep = SweepModel().fit(tr)
        return lin, sd, len(past)

    def day_signal(self, d: date) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """(ts, z, sweep-down risk, sweep-up risk) for every processed row of day d, plus info."""
        lin, sd, npast = self.fit(d)
        bp = self.root / self.source / f"book_{d:%Y-%m-%d}.parquet"
        if lin is None or not bp.exists():
            e = np.zeros(0)
            return np.zeros(0, np.int64), e, e, e, {"train_days": npast}
        ds = self._book(d)
        X = ds.select(FEATURES).fill_null(0.0).fill_nan(0.0).to_numpy()
        z = lin.predict(X) / sd
        info = {"train_days": npast, "pred_sd_ticks": sd}
        y = ds[TARGET].to_numpy()
        ok = ~np.isnan(y)
        if ok.sum() > 10:  # how good the signal was on this unseen day, for the log
            info["corr_test"] = float(np.corrcoef(z[ok], y[ok])[0, 1])
        risk = self.sweep.risk(ds)
        for side, key in (("sweep_down", "auc_down"), ("sweep_up", "auc_up")):
            lab = ds[side].to_numpy()
            m = ~ds[side].is_null().to_numpy()
            lab = lab[m].astype(bool)
            if 0 < lab.sum() < len(lab):
                info[key] = float(roc_auc_score(lab, risk[side][m]))
                info[key.replace("auc", "rate")] = float(lab.mean())
        return ds["ts"].to_numpy().astype(np.int64), z, risk["sweep_down"], risk["sweep_up"], info
