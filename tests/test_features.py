import numpy as np
import polars as pl

from src.features.dataset import build_day, future_change, trailing_sum
from src.features.microstructure import price_impact, touch_flows
from src.models.baselines import Linear, walk_forward


def test_trailing_sum_and_future_change_are_causal_and_aligned():
    ts = np.array([0, 100, 200, 1100, 1200])
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # window 1000 ms: row at 1100 sums rows with ts in (100, 1100] -> 3 + 4; row at 1200 -> 4 + 5
    assert trailing_sum(ts, x, 1000).tolist() == [1, 3, 6, 7, 9]
    f = future_change(ts, x, 1000)
    # t=0 -> last row with ts <= 1000 is ts=200 (x=3): 3-1 = 2; t=200 -> ts<=1200 -> 5-3 = 2
    assert f[0] == 2 and f[2] == 2
    assert np.isnan(f[3]) and np.isnan(f[4])        # horizon runs past the end


def synthetic_events(n=6000, seed=0):
    """Mid follows queue imbalance: when bids dominate, the next move is up more often."""
    rng = np.random.default_rng(seed)
    ts = np.arange(n) * 100
    bid = np.empty(n)
    bid[0] = 100.0
    qi = np.empty(n)                       # persistent imbalance (AR(1)), clipped to [-1, 1]
    qi[0] = 0.0
    for i in range(1, n):
        qi[i] = 0.97 * qi[i - 1] + rng.normal(0, 0.15)
    qi = np.clip(qi, -0.99, 0.99)
    for i in range(1, n):
        step = 0.1 if rng.random() < 0.5 + 0.3 * qi[i - 1] else -0.1
        bid[i] = bid[i - 1] + (step if rng.random() < 0.3 else 0.0)
    bq = 5 * (1 + qi)
    aq = 5 * (1 - qi) + 1e-3
    buy = rng.exponential(0.1, n)
    sell = rng.exponential(0.1, n)
    return pl.DataFrame({
        "ts": ts, "best_bid": bid, "best_ask": bid + 0.1, "bid_qty": bq, "ask_qty": aq,
        "mid_price": bid + 0.05, "spread": np.full(n, 0.1),
        "queue_imbalance": (bq - aq) / (bq + aq), "depth_imbalance_5": (bq - aq) / (bq + aq),
        "microprice": (bid * aq + (bid + 0.1) * bq) / (bq + aq),
        "ofi": rng.normal(0, 1, n), "buy_volume": buy, "sell_volume": sell,
    })


def test_dataset_and_baselines_find_planted_signal():
    ev = synthetic_events()
    ds = build_day(ev).with_columns(pl.lit("2025-01-01").alias("day"))
    assert ds["dmid_1s"].null_count() > 0               # last second has no label
    res = walk_forward(ds, 1000)
    row = res.row(0, named=True)
    assert row["hit_rate_logistic"] > 0.55              # planted signal is recovered out of sample
    assert row["corr_oos"] > 0.05


def test_linear_matches_numpy():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = 2 + X @ np.array([1.0, -0.5, 0.0]) + rng.normal(0, 0.01, 200)
    m = Linear(("a", "b", "c")).fit(X, y)
    np.testing.assert_allclose(m.coef, [2, 1, -0.5, 0], atol=0.01)


def test_microstructure_tables():
    ev = synthetic_events(3000)
    imp = price_impact(ev, n_bins=5)
    assert imp.height <= 5 and imp["n"].sum() > 100
    fl = touch_flows(ev)
    # cancellation lower bounds are never negative
    assert (fl["bid_cancel_lb"].drop_nulls() >= 0).all() and (fl["ask_cancel_lb"].drop_nulls() >= 0).all()


def test_touch_scale_uses_only_the_past():
    from src.features.dataset import touch_scale
    ts = np.arange(0, 7_200_000, 100)                 # 2 hours of 100 ms rows
    touch = np.full(len(ts), 5.0)
    touch[ts >= 3_600_000] = 20.0                     # size jumps at t = 1 h
    sc = touch_scale(ts, touch)
    assert np.all(sc[ts < 3_601_000] == 5.0)          # nothing before (or in the second of) the jump sees it
    late = sc[ts >= 7_000_000]
    assert np.all(late == 20.0)                       # an hour later the median has moved fully
    # changing the future never changes the past
    touch2 = touch.copy(); touch2[ts >= 5_000_000] = 999.0
    sc2 = touch_scale(ts, touch2)
    assert np.array_equal(sc[ts < 5_001_000], sc2[ts < 5_001_000])
    # brute force check of the rolling median at a few rows
    sec = ts // 1000
    for i in (12_345, 40_000, 60_001):
        past = np.unique(sec[sec < sec[i]])
        past = past[past > sec[i] - 1 - 3600]
        vals = [touch[np.nonzero(sec == p)[0][-1]] for p in past]
        assert sc[i] == np.median(vals)
