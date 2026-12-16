"""Do non-linear models predict the next mid move better than the linear baseline?

Same task and walk-forward as src.models.baselines (direction of the next move, where the mid moved):
  logistic      logistic regression on the baseline features
  gbt           gradient-boosted trees (HistGradientBoostingClassifier), same features
  gbt_plus      the same trees plus the sweep features (trade count, volume, volatility, jumps,
                touch sizes, depth behind the touch)
Trees can pick up interactions and thresholds. Their settings are fixed in advance; early stopping uses
training days only.

    python -m src.models.nonlinear --source tardis
    python -m src.models.nonlinear --source tardis --horizons 1000"""
from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.backtest.signal import SWEEP_EXTRA, sweep_frame
from src.config import PROCESSED_DIR
from src.features.dataset import FEATURES, HORIZONS_MS, _name, build_day, processed_days

PLUS = (*FEATURES, *SWEEP_EXTRA)


def load(source: str, every_ms: int = 1_000, root: Path = PROCESSED_DIR) -> pl.DataFrame:
    """One row per second per day: all features + future moves (dmid_*)."""
    parts = []
    for d in processed_days(source, root):
        ev = pl.read_parquet(root / source / f"book_{d:%Y-%m-%d}.parquet")
        ds = build_day(ev)
        df = sweep_frame(ev, ds).with_columns(ds.select(pl.col("^dmid_.*$")))
        df = df.filter((pl.col("ts") // every_ms) != (pl.col("ts") // every_ms).shift(1).fill_null(-1))
        parts.append(df.with_columns(pl.lit(d).alias("day")))
    if not parts:
        raise FileNotFoundError(f"No processed days in {root / source}")
    return pl.concat(parts)


def gbt() -> HistGradientBoostingClassifier:
    # fixed settings; early stopping on the last 10% of the training rows
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, random_state=0)


def _xy(df: pl.DataFrame, target: str, feats) -> tuple[np.ndarray, np.ndarray]:
    d = df.drop_nulls(target).filter(pl.col(target) != 0)        # only rows where the mid moved
    X = d.select(feats).fill_null(0.0).fill_nan(0.0).to_numpy()
    return X, d[target].to_numpy() > 0


def _score(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    return float(np.mean((p > 0.5) == y)), float(roc_auc_score(y, p))


def walk_forward(ds: pl.DataFrame, horizon_ms: int, verbose: bool = True) -> pl.DataFrame:
    target = f"dmid_{_name(horizon_ms)}"
    days = sorted(ds["day"].unique().to_list())
    rows = []
    for k in range(1, len(days)):
        t0 = time.time()
        tr, te = ds.filter(pl.col("day") < days[k]), ds.filter(pl.col("day") == days[k])
        r = {"test_day": str(days[k])}
        # logistic baseline, standardised as in src.models.baselines
        Xtr, ytr = _xy(tr, target, FEATURES)
        Xte, yte = _xy(te, target, FEATURES)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
        p = LogisticRegression(max_iter=1000).fit((Xtr - mu) / sd, ytr).predict_proba((Xte - mu) / sd)[:, 1]
        r["hit_logistic"], r["auc_logistic"] = _score(yte, p)
        p = gbt().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        r["hit_gbt"], r["auc_gbt"] = _score(yte, p)
        Xtr, ytr = _xy(tr, target, PLUS)
        Xte, yte = _xy(te, target, PLUS)
        p = gbt().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        r["hit_gbt_plus"], r["auc_gbt_plus"] = _score(yte, p)
        r["n_test"] = len(yte)
        rows.append(r)
        if verbose:
            print(f"  {days[k]}  AUC logistic {r['auc_logistic']:.3f}  gbt {r['auc_gbt']:.3f}  "
                  f"gbt_plus {r['auc_gbt_plus']:.3f}  ({time.time() - t0:,.0f} s)", flush=True)
    return pl.DataFrame(rows)


def summarise(wf: pl.DataFrame) -> pl.DataFrame:
    out = {"test_days": wf.height}
    for m in ("logistic", "gbt", "gbt_plus"):
        out[f"auc_{m}"] = wf[f"auc_{m}"].mean()
        out[f"hit_{m}"] = wf[f"hit_{m}"].mean()
    out["days_gbt>logistic"] = int((wf["auc_gbt"] > wf["auc_logistic"]).sum())
    out["days_gbt_plus>logistic"] = int((wf["auc_gbt_plus"] > wf["auc_logistic"]).sum())
    return pl.DataFrame([out])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="tardis")
    p.add_argument("--horizons", type=int, nargs="*", default=list(HORIZONS_MS), help="ms")
    a = p.parse_args()
    ds = load(a.source)
    print(f"{ds.height:,} rows (1 per second) from {ds['day'].n_unique()} days\n")
    pl.Config.set_tbl_rows(100).set_tbl_cols(20).set_tbl_width_chars(220).set_float_precision(3)
    for h in a.horizons:
        print(f"=== horizon {_name(h)}: direction of the next move, walk-forward ===")
        wf = walk_forward(ds, h)
        print(wf)
        print(summarise(wf))
        print()
    print("""How to read it:
  hit = share of moves whose direction was called right; auc = ranking quality (0.5 = coin flip).
  Each test day is predicted by models trained only on earlier days.""")


if __name__ == "__main__":
    main()
