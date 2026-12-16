"""Prediction baselines: how much of the next price move do simple models explain?

  * linear regression:   dmid_h (ticks) on src.features.dataset.FEATURES
  * logistic regression: up vs down, on rows where the mid moved
Always tested on unseen data: walk-forward across days (train on all earlier days, test on the next),
or the first 70% / last 30% of a single day.

    python -m src.models.baselines --source tardis
    python -m src.models.baselines --source hf --horizons 1000 5000"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.features.dataset import FEATURES, HORIZONS_MS, _name, load_dataset


# ----- models -----
@dataclass
class Linear:
    """Ordinary least squares with intercept, written out directly."""
    features: tuple[str, ...] = FEATURES
    coef: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Linear":
        A = np.column_stack([np.ones(len(X)), X])
        self.coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.coef[0] + X @ self.coef[1:]

    def coef_table(self) -> dict:
        return {"intercept": self.coef[0], **dict(zip(self.features, self.coef[1:]))}


def xy(df: pl.DataFrame, target: str, features=FEATURES) -> tuple[np.ndarray, np.ndarray]:
    d = df.drop_nulls([target, *features])
    return d.select(features).to_numpy(), d[target].to_numpy()


def r2(y, p) -> float:
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def evaluate(train: pl.DataFrame, test: pl.DataFrame, horizon_ms: int, features=FEATURES) -> dict:
    h = _name(horizon_ms)
    Xtr, ytr = xy(train, f"dmid_{h}", features)
    Xte, yte = xy(test, f"dmid_{h}", features)
    lin = Linear(tuple(features)).fit(Xtr, ytr)
    p = lin.predict(Xte)
    moved = yte != 0
    out = {
        "horizon": h, "n_train": len(ytr), "n_test": len(yte),
        "share_unchanged": float(np.mean(~moved)),
        "r2_oos": r2(yte, p),
        "corr_oos": float(np.corrcoef(p, yte)[0, 1]) if len(yte) > 2 else np.nan,
        "hit_rate_linear": float(np.mean(np.sign(p[moved]) == np.sign(yte[moved]))) if moved.any() else np.nan,
    }
    # logistic: up vs down, only where the mid moved
    mtr = ytr != 0
    if mtr.sum() > 50 and moved.sum() > 10 and len(np.unique(np.sign(ytr[mtr]))) == 2:
        mu, sd = Xtr[mtr].mean(0), Xtr[mtr].std(0) + 1e-12
        clf = LogisticRegression(max_iter=1000).fit((Xtr[mtr] - mu) / sd, ytr[mtr] > 0)
        prob = clf.predict_proba((Xte[moved] - mu) / sd)[:, 1]
        out["hit_rate_logistic"] = float(np.mean((prob > 0.5) == (yte[moved] > 0)))
        out["auc_logistic"] = float(roc_auc_score(yte[moved] > 0, prob)) if len(np.unique(yte[moved] > 0)) == 2 else np.nan
    return out, lin


def walk_forward(ds: pl.DataFrame, horizon_ms: int, features=FEATURES) -> pl.DataFrame:
    days = sorted(ds["day"].unique().to_list())
    rows = []
    if len(days) == 1:
        d = ds.sort("ts")
        cut = d["ts"].quantile(0.7)
        res, _ = evaluate(d.filter(pl.col("ts") <= cut), d.filter(pl.col("ts") > cut), horizon_ms, features)
        rows.append({"test_day": str(days[0]) + " (last 30%)", **res})
    else:
        for k in range(1, len(days)):
            res, _ = evaluate(ds.filter(pl.col("day") < days[k]), ds.filter(pl.col("day") == days[k]), horizon_ms, features)
            rows.append({"test_day": str(days[k]), **res})
    return pl.DataFrame(rows)


def per_day_coefficients(ds: pl.DataFrame, horizon_ms: int, features=FEATURES) -> pl.DataFrame:
    """Fits the linear model per day. Stable signs and sizes point to a lasting signal."""
    rows = []
    for d in sorted(ds["day"].unique().to_list()):
        X, y = xy(ds.filter(pl.col("day") == d), f"dmid_{_name(horizon_ms)}", features)
        if len(y) > len(features) + 10:
            rows.append({"day": str(d), **Linear(tuple(features)).fit(X, y).coef_table()})
    return pl.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["tardis", "hf"], default="tardis")
    p.add_argument("--horizons", type=int, nargs="*", default=list(HORIZONS_MS), help="ms")
    p.add_argument("--every-ms", type=int, default=1000, help="sample spacing for the dataset")
    p.add_argument("--day-median-scale", action="store_true",
                   help="old OFI scaling (whole-day median, peeks ahead); only to compare with the fixed one")
    a = p.parse_args()
    ds = load_dataset(a.source, every_ms=a.every_ms, day_median_scale=a.day_median_scale)
    print(f"{ds.height:,} rows from {ds['day'].n_unique()} day(s)\n")
    pl.Config.set_tbl_cols(20).set_tbl_width_chars(200).set_float_precision(3)
    for h in a.horizons:
        print(f"=== horizon {_name(h)}: out-of-sample ===")
        print(walk_forward(ds, h))
        print(f"--- horizon {_name(h)}: per-day linear coefficients (ticks per unit of feature) ---")
        print(per_day_coefficients(ds, h))
        print()


if __name__ == "__main__":
    main()
