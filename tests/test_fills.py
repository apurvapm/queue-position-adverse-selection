from datetime import date

import numpy as np
import polars as pl
import pytest

from src.data.book_valid import add_book_valid, invalid_intervals, overlaps
from src.data.reconstruct import Replayer
from src.fills.simulator import QueueSim
from tests.test_reconstruct import depth_rows, snapshot_rows, with_ts


def run(snaps, depth, trades, **kw):
    r = Replayer(snaps, 0, 100_000, max_depth=None, sample_ms=1_000)
    sim = QueueSim(trades, 0, 100_000, **{"entry_ms": 1_000_000, "horizon_ms": 60_000, **kw})
    r.hook = sim
    r.feed(with_ts(depth))
    r.finish()
    return sim, sim.finish()


def trades_df(rows):  # (ts, price, qty, sell_aggressor)
    return pl.DataFrame({"ts": [r[0] for r in rows], "price": [r[1] for r in rows],
                         "quantity": [r[2] for r in rows], "buyer_maker": [r[3] for r in rows]})


@pytest.fixture
def scenario():
    snaps = pl.DataFrame(snapshot_rows(0, 100, [(100.0, 2.0), (99.9, 1.0)], [(100.1, 1.0), (100.2, 1.0)]))
    depth = pl.DataFrame(
        depth_rows(500, 101, 101, [("ask", 100.3, 1.0)])     # orders are placed here, against the snapshot
        + depth_rows(1_000, 102, 102, [("bid", 100.0, 3.0)])  # +1 joins behind us
        + depth_rows(1_500, 103, 103, [("bid", 100.0, 2.5)])  # 0.5 cancelled: ahead or behind?
        + depth_rows(2_100, 104, 104, [("bid", 100.0, 0.9)])  # reflects the 1.6 trade
        + depth_rows(2_600, 105, 105, [("ask", 100.1, 0.0)])
        + depth_rows(3_100, 106, 106, [("bid", 100.0, 0.85)])
        + depth_rows(3_600, 107, 107, [("bid", 100.0, 0.75)])
        + depth_rows(4_100, 108, 108, [("bid", 100.0, 0.0)])
        + depth_rows(9_000, 109, 109, [("ask", 100.4, 1.0)])
    )
    trades = trades_df([
        (2_000, 100.0, 1.6, True),     # sells hit our bid level
        (2_500, 100.1, 1.002, False),  # buy takes the whole ask queue and our 0.001
        (3_000, 100.0, 0.05, True),
        (3_500, 100.0, 0.10, True),
        (4_000, 99.9, 0.5, True),      # trades below our bid: trade-through
    ])
    return snaps, depth, trades


def test_queue_rules(scenario):
    sim, orders = run(*scenario)
    assert orders.height == 2
    bid = orders.filter(pl.col("is_bid")).row(0, named=True)
    ask = orders.filter(~pl.col("is_bid")).row(0, named=True)
    assert bid["level0"] == 2.0 and bid["t0"] == 0
    # ahead after the cancel: pess 2.0, prop 2 - 0.5*2/3 = 1.667, opt 1.5
    assert bid["fill_ms_opt"] == 2_000 and bid["kind_opt"] == "queue"    # 1.6 > 1.5
    assert bid["fill_ms_prop"] == 3_500 and bid["kind_prop"] == "queue"  # 1.667 - 1.6 - 0.05 < 0.1
    assert bid["fill_ms_pess"] == 4_000 and bid["kind_pess"] == "through"
    # mix: 2 - 0.1*0.5*2/3 = 1.967 ahead; after 1.6 + 0.05 + 0.1 traded, 0.217 left -> through at 4 s
    assert bid["fill_ms_mix"] == 4_000 and bid["kind_mix"] == "through"
    assert ask["fill_ms_pess"] == ask["fill_ms_opt"] == 2_500 and ask["kind_pess"] == "queue"
    assert orders["valid"].all()


def test_cross_fill_and_no_fill():
    snaps = pl.DataFrame(snapshot_rows(0, 100, [(100.0, 1.0)], [(100.1, 1.0)]))
    depth = pl.DataFrame(
        depth_rows(500, 101, 101, [("ask", 100.2, 1.0)])
        + depth_rows(1_000, 102, 102, [("bid", 100.0, 0.0), ("bid", 99.9, 1.0), ("ask", 100.1, 0.0), ("ask", 100.0, 2.0)])
        + depth_rows(1_100, 103, 103, [("ask", 100.2, 2.0)])
    )
    _, orders = run(snaps, depth, trades_df([(10, 100.0, 0.0, True)]))
    bid = orders.filter(pl.col("is_bid")).row(0, named=True)
    ask = orders.filter(~pl.col("is_bid")).row(0, named=True)
    assert bid["kind_pess"] == "cross" and bid["fill_ms_pess"] == 1_100
    assert ask["fill_ms_pess"] is None and ask["fill_ms_opt"] is None


def test_bad_trade_marks_orders_invalid(scenario):
    snaps, depth, trades = scenario
    # a SELL printing $5 above our ask: impossible with a correct book
    trades = pl.concat([trades, trades_df([(3_050, 105.0, 0.01, True)])]).sort("ts")
    sim, orders = run(snaps, depth, trades)
    assert sim.bad_trades == [3_050]
    assert not orders["valid"].any()


@pytest.mark.parametrize("catch_up_ms,bad", [(1_250, []), (2_500, [1_200])])
def test_wrong_side_trade_counts_only_if_book_stays_wrong(catch_up_ms, bad):
    """A sell $0.60 above our ask is fine if the book gets there within 1 s (batched updates)."""
    snaps = pl.DataFrame(snapshot_rows(0, 100, [(100.0, 1.0)], [(100.1, 1.0), (100.2, 1.0)]))
    depth = pl.DataFrame(
        depth_rows(500, 101, 101, [("bid", 99.9, 1.0)])
        + depth_rows(catch_up_ms, 102, 102, [("ask", 100.1, 0.0), ("ask", 100.2, 0.0), ("ask", 100.8, 1.0)])
        + depth_rows(5_000, 103, 103, [("bid", 99.8, 1.0)])
    )
    sim, orders = run(snaps, depth, trades_df([(1_200, 100.7, 0.01, True)]))
    assert sim.n_candidates == 1 and sim.bad_trades == bad
    assert orders["valid"].all() == (not bad)


def test_invalid_intervals_and_overlaps():
    iv = invalid_intervals([10_000, 10_500, 50_000], resync_ts=[20_000], pad_ms=1_000, max_extend_ms=60_000)
    # 10_000 and 10_500 extend to the resync at 20_000; 50_000 has no later resync
    assert iv.tolist() == [[9_000, 20_000], [49_000, 51_000]]
    assert overlaps([0, 15_000, 30_000, 50_500], [8_999, 16_000, 40_000, 60_000], iv).tolist() == [False, True, False, True]


def test_add_book_valid():
    ev = pl.DataFrame({"ts": [0, 1_000, 2_000, 10_000], "best_bid": [100.0] * 4, "best_ask": [100.1] * 4})
    # a buy 3 ticks above the ask is a normal sweep; a buy below the bid is not
    tr = pl.DataFrame({"ts": [1_500, 1_600, 9_000], "price": [100.4, 100.4, 99.0], "buyer_maker": [False, False, False]})
    out = add_book_valid(ev, tr)
    assert out["book_valid"].to_list() == [True, True, True, False]


def test_sweep_is_not_bad_but_wrong_side_is():
    from src.data.book_valid import is_bad_trade
    assert not is_bad_trade(102.0, False, 100.0, 100.1)   # buy sweeping $1.90 above the ask
    assert is_bad_trade(102.0, True, 100.0, 100.1)        # sell above the ask
    assert is_bad_trade(99.0, False, 100.0, 100.1)        # buy below the bid
    assert is_bad_trade(115.0, False, 100.0, 100.1)       # $15 away: too far either way


def fake_events(n=2_000, seed=0):
    """100 ms book rows with a one-tick spread and a mid that steps up by a tick every 10 s."""
    from src.features.orderbook import add_book_features
    rng = np.random.default_rng(seed)
    ts = np.arange(n) * 100
    bid = 100.0 + (ts // 10_000) * 0.1
    return add_book_features(pl.DataFrame({
        "ts": ts, "best_bid": bid, "best_ask": bid + 0.1,
        "bid_qty": rng.uniform(0.5, 2, n), "ask_qty": rng.uniform(0.5, 2, n),
        "bid_depth_5": rng.uniform(5, 10, n), "ask_depth_5": rng.uniform(5, 10, n),
        "ofi": rng.normal(0, 1, n), "buy_volume": rng.uniform(0, 1, n), "sell_volume": rng.uniform(0, 1, n),
    }))


def test_enrich_day_markout_signs():
    from src.models.fill import enrich_day
    ev = fake_events()
    orders = pl.DataFrame({
        "oid": [0, 1], "is_bid": [True, False], "price": [100.0, 100.1], "t0": [5_000, 5_000],
        "t_end": [65_000, 65_000], "level0": [1.0, 1.0], "spread0_ticks": [1, 1], "opp_qty0": [1.0, 1.0],
        "fill_ms_pess": [1_000, 1_000], "kind_pess": ["queue", "queue"],
        "fill_ms_mix": [1_000, 1_000], "kind_mix": ["queue", "queue"],
        "fill_ms_prop": [1_000, None], "kind_prop": ["queue", None],
        "fill_ms_opt": [1_000, 1_000], "kind_opt": ["queue", "queue"],
        "valid": [True, True], "complete": [True, True],
    })
    o = enrich_day(orders, ev).sort("oid")
    # filled at 6 s; mid is 100.05 until 10 s, then 100.15
    assert o["mo_1s_pess"].to_list() == pytest.approx([0.5, 0.5])        # half a spread each
    assert o["mo_5s_pess"].to_list() == pytest.approx([1.5, -0.5])       # price rose: good for bid, bad for ask
    assert o["mo_1s_prop"][1] is None
    assert o["own_imb"][0] == pytest.approx(-o["own_imb"][1])


def test_walk_forward_runs_on_two_days():
    from src.models.fill import fill_curve, walk_forward, by_bucket
    rng = np.random.default_rng(1)
    n = 4_000
    imb = rng.uniform(-1, 1, n)
    filled = rng.uniform(size=n) < 0.5 - 0.4 * imb          # bigger own queue -> fills less
    df = pl.DataFrame({
        "day": [date(2026, 1, 1)] * (n // 2) + [date(2026, 2, 1)] * (n // 2),
        "price": 100.0, "own_imb": imb, "own_depth_imb": 0.0, "own_ofi_1s": 0.0, "own_trade_imb_1s": 0.0,
        "log_queue": 0.0, "spread_ticks": 1.0,
        "f": filled, "mo_5s_prop": np.where(filled, 0.5 - 2 * (imb < 0), np.nan),
    }).with_columns(
        pl.col("mo_5s_prop").fill_nan(None),
        *[pl.when(pl.col("f")).then(pl.lit(ms)).otherwise(None).alias(f"fill_ms_{r}")
          for r, ms in (("pess", 2_000), ("mix", 1_500), ("prop", 1_000), ("opt", 500))],
        pl.when(pl.col("f")).then(pl.lit("queue")).otherwise(None).alias("kind_prop"),
    )
    wf = walk_forward(df, "prop", 5, 5)
    assert wf.height == 1 and wf["auc_fill"][0] > 0.65
    assert wf["EV_selected"][0] > wf["EV_all"][0]
    assert fill_curve(df)["P(fill<=5s)"][2] == pytest.approx(filled.mean())
    assert by_bucket(df, "prop", 5, 5).height == 5
