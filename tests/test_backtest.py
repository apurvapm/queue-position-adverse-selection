import numpy as np
import polars as pl
import pytest

from src.backtest.engine import Agent, Backtest, BacktestReplayer
from tests.test_reconstruct import depth_rows, snapshot_rows, with_ts


def run(snaps, depth, trades, agents, start=0, end=100_000):
    bt = Backtest(agents, trades, max_fills=10_000)
    r = BacktestReplayer(snaps, start, end, bt, max_depth=None)
    r.feed(depth if "ts" in depth.columns else with_ts(depth))
    r.finish()
    fills, summary, _ = r.results()
    return fills, summary, bt


def trades_df(rows):  # (ts, price, qty, sell_aggressor)
    return pl.DataFrame({"ts": [r[0] for r in rows], "price": [r[1] for r in rows],
                         "quantity": [r[2] for r in rows], "buyer_maker": [r[3] for r in rows]})


SNAP = pl.DataFrame(snapshot_rows(0, 100, [(100.0, 2.0), (99.9, 1.0)], [(100.1, 2.0), (100.2, 1.0)]))


def test_latency_queue_fill_and_pnl():
    depth = pl.DataFrame(
        depth_rows(100, 101, 101, [("bid", 99.8, 1.0)])     # first decision: bid 100.0, ask 100.1
        + depth_rows(5_000, 102, 102, [("bid", 99.7, 1.0)])
    )
    trades = trades_df([
        (110, 100.0, 5.0, True),     # before our bid arrives (100 + 50 ms latency): not ours
        (200, 100.0, 1.0, True),     # after arrival: queue ahead was 2.0 -> 1.0 left
        (300, 100.0, 1.0005, True),  # 1.0 ahead + 0.0005 of our 0.001 -> partial fill
        (400, 100.0, 0.01, True),    # rest of our order
    ])
    fills, summary, _ = run(SNAP, depth, trades, [Agent("pess", 50, -1.01, 0.005, 0.001)])
    bids = fills.filter(pl.col("is_bid"))
    assert bids["t"].to_list() == [300, 400]
    assert np.allclose(bids["qty"].to_list(), [0.0005, 0.0005])
    s = summary.row(0, named=True)
    assert s["pos_end"] == pytest.approx(0.001)
    assert s["cash"] == pytest.approx(-0.1)                      # paid 100.0 x 0.001
    # mid at the end = (100.0 + 100.1) / 2 -> marked PnL = +0.05 tick-units x 0.001
    assert s["pnl_gross"] == pytest.approx(0.001 * 0.05)


def test_through_fill_and_cancel_when_touch_moves():
    snap = pl.DataFrame(snapshot_rows(0, 100, [(100.0, 2.0), (99.9, 1.0)], [(100.2, 2.0), (100.3, 1.0)]))
    depth = pl.DataFrame(
        depth_rows(100, 101, 101, [("bid", 99.8, 1.0)])
        + depth_rows(1_000, 102, 102, [("bid", 100.1, 1.0)])    # new best bid: our 100.0 bid is behind
        + depth_rows(5_000, 103, 103, [("bid", 99.7, 1.0)])
    )
    trades = trades_df([(1_010, 100.0, 5.0, True),     # before the cancel lands (1_000 + 20): still ours
                        (1_100, 99.9, 1.0, True)])     # after: the requoted bid at 100.1 is traded through
    fills, summary, bt = run(snap, depth, trades, [Agent("opt", 20, -1.01, 0.005, 0.001)])
    b = fills.filter(pl.col("is_bid"))
    assert b["t"].to_list() == [1_010, 1_100]
    assert b["price"].to_list() == pytest.approx([100.0, 100.1])
    assert b["kind"].to_list() == ["queue", "through"]
    s = summary.row(0, named=True)
    assert s["cancels"] >= 1 and s["sent"] >= 3            # bid, ask, then the requoted bid


def test_imbalance_filter_and_position_limit():
    # bid side thin (1 vs 9): an agent needing own_imb >= 0 does not bid
    snap = pl.DataFrame(snapshot_rows(0, 100, [(100.0, 1.0)], [(100.1, 9.0)]))
    depth = pl.DataFrame(depth_rows(100, 101, 101, [("bid", 99.8, 1.0)])
                         + depth_rows(5_000, 102, 102, [("bid", 99.7, 1.0)]))
    trades = trades_df([(1_000, 99.9, 1.0, True), (2_000, 100.2, 1.0, False)])   # through both sides
    agents = [Agent("pess", 10, -1.01, 0.005, 0.001), Agent("pess", 10, 0.0, 0.005, 0.001),
              Agent("pess", 10, -1.01, 0.0005, 0.001)]
    fills, summary, _ = run(snap, depth, trades, agents)
    by = {a: fills.filter(pl.col("agent") == a) for a in range(3)}
    assert by[0].height == 2                                   # always-quote: bid and ask filled
    assert by[1].filter(pl.col("is_bid")).height == 0          # thin bid side: never quoted
    assert by[1].filter(~pl.col("is_bid")).height == 1
    # max_pos 0.0005 < size: any fill would exceed it, so no new order on the side that adds risk
    # once filled; it still starts flat, so both sides are quoted initially
    assert summary["max_abs_pos"][2] <= 0.001 + 1e-12


def test_random_market_is_consistent():
    from tests.test_fast import market
    snaps, depth, trades, end = market(n_msgs=6_000, seed=11)
    agents = [Agent(r, l, m, 0.003, 0.001) for r in ("pess", "opt") for l in (0, 50) for m in (-1.01, 0.3)]
    fills, summary, _ = run(snaps, depth, trades, agents, start=0, end=end)
    assert fills.height > 0
    for a in range(len(agents)):
        f = fills.filter(pl.col("agent") == a)
        signed = (f["qty"] * pl.Series([1.0 if b else -1.0 for b in f["is_bid"]])).sum() if f.height else 0.0
        cash = -(f["qty"] * f["price"] * pl.Series([1.0 if b else -1.0 for b in f["is_bid"]])).sum() if f.height else 0.0
        s = summary.row(a, named=True)
        assert s["pos_end"] == pytest.approx(signed, abs=1e-9)
        assert s["cash"] == pytest.approx(cash, abs=1e-6)
        assert s["max_abs_pos"] <= 0.003 + 0.001 + 1e-9         # limit + at most one order in flight
    # optimistic queue rule fills at least as often as pessimistic, same latency and filter
    n = summary.group_by("rule").agg(pl.col("fills").sum())
    d = dict(zip(n["rule"].to_list(), n["fills"].to_list()))
    assert d["opt"] >= d["pess"]


def test_offset_order_rests_behind_touch_and_signal_gate():
    # offset 1: bid rests at 99.9 (behind 100.0); when the 100.0 level is gone, it is at the touch,
    # ahead of everyone who arrives later, and a sell at 99.9 fills it from its old queue place
    depth = pl.DataFrame(
        depth_rows(100, 101, 101, [("bid", 99.8, 1.0)])
        + depth_rows(1_000, 102, 102, [("bid", 100.0, 0.0)])              # touch moves down onto us
        + depth_rows(1_050, 103, 103, [("bid", 99.9, 3.0)])               # others join behind us
        + depth_rows(5_000, 104, 104, [("bid", 99.7, 1.0)])
    )
    trades = trades_df([(1_100, 99.9, 1.0005, True)])     # 1.0 was ahead of us at 99.9 (snapshot qty)
    ag_off = Agent("pess", 10, -1.01, 0.005, 0.001, 1, -99.0)
    ag_sig = Agent("pess", 10, -1.01, 0.005, 0.001, 1, 0.5)   # model says "down": no bid
    sig_ts, sig_z = np.array([0]), np.array([-1.0])
    bt = Backtest([ag_off, ag_sig], trades, max_fills=100, sig_ts=sig_ts, sig_z=sig_z)
    r = BacktestReplayer(SNAP, 0, 100_000, bt, max_depth=None)
    r.feed(with_ts(depth))
    r.finish()
    fills, summary, _ = r.results()
    f0 = fills.filter((pl.col("agent") == 0) & pl.col("is_bid"))
    assert f0["t"].to_list() == [1_100] and f0["price"][0] == pytest.approx(99.9)
    assert f0["qty"][0] == pytest.approx(0.0005)                       # partial: 1.0005 - 1.0 ahead
    assert fills.filter((pl.col("agent") == 1) & pl.col("is_bid")).height == 0
    assert summary["strategy"].to_list() == ["off1|nosig", "off1|z>=0.5"]


def test_sweep_filter_blocks_only_the_risky_side():
    # same market as above; down-sweep risk 3x normal: sweep_max 2 drops the bid, sweep_max 5 keeps it
    depth = pl.DataFrame(
        depth_rows(100, 101, 101, [("bid", 99.8, 1.0)])
        + depth_rows(1_000, 102, 102, [("bid", 100.0, 0.0)])
        + depth_rows(1_050, 103, 103, [("bid", 99.9, 3.0)])
        + depth_rows(5_000, 104, 104, [("bid", 99.7, 1.0)])
    )
    trades = trades_df([(1_100, 99.9, 1.0005, True)])
    keep = Agent("pess", 10, -1.01, 0.005, 0.001, 1, -99.0, 5.0)
    drop = Agent("pess", 10, -1.01, 0.005, 0.001, 1, -99.0, 2.0)
    bt = Backtest([keep, drop], trades, max_fills=100, sig_ts=np.array([0]), sig_z=np.array([0.0]),
                  sig_rd=np.array([3.0]), sig_ru=np.array([0.5]))
    r = BacktestReplayer(SNAP, 0, 100_000, bt, max_depth=None)
    r.feed(with_ts(depth))
    r.finish()
    fills, summary, _ = r.results()
    assert fills.filter((pl.col("agent") == 0) & pl.col("is_bid")).height == 1
    assert fills.filter((pl.col("agent") == 1) & pl.col("is_bid")).height == 0
    s = summary.sort("agent")
    assert s["sent"][1] > 0                       # the ask side is still quoted
    assert s["strategy"].to_list() == ["off1|nosig|sw<=5", "off1|nosig|sw<=2"]


def test_sweep_labels_and_features_are_causal():
    from src.backtest.signal import sweep_frame, SWEEP_TICKS
    from src.features.dataset import build_day
    n = 400
    ts = np.arange(n) * 100
    bid = np.full(n, 1000.0)
    bid[200:] -= SWEEP_TICKS * 0.1           # down sweep at row 200 (t = 20 s)
    ev = pl.DataFrame({"ts": ts, "last_update_id": np.arange(n), "best_bid": bid, "bid_qty": 5.0,
                       "best_ask": bid + 0.1, "ask_qty": 5.0, "bid_depth_5": 20.0, "ask_depth_5": 20.0,
                       "crossed": False, "ofi": 0.0, "n_messages": 1, "buy_volume": 0.0,
                       "sell_volume": 0.0, "n_trades": 0, "mid_price": bid + 0.05, "spread": 0.1,
                       "queue_imbalance": 0.0, "depth_imbalance_5": 0.0, "microprice": bid + 0.05,
                       "trade_imbalance": 0.0})
    sw = sweep_frame(ev, build_day(ev))
    lab = sw["sweep_down"].to_numpy()
    assert lab[190:200].all() and not lab[189] and not lab[200]   # only rows with t in [19 s, 20 s)
    assert not sw["sweep_up"][:390].any()
    assert sw["sweeps_30s"][199] == 0 and sw["sweeps_30s"][200] == 1   # feature only after the jump


def test_front_of_queue_on_new_level():
    # bid touch steps up from 100.0 to a NEW level 100.1 that already shows 2.0 from others.
    # normal agent: joins behind those 2.0 -> a 1.0 sell at 100.1 does not fill it.
    # front_new: first in the new level -> filled 0.001 by that sell. front_all: same.
    depth = pl.DataFrame(
        depth_rows(100, 101, 101, [("bid", 99.8, 1.0)])
        + depth_rows(1_000, 102, 102, [("ask", 100.1, 0.0), ("bid", 100.1, 2.0)])
        + depth_rows(5_000, 104, 104, [("bid", 99.7, 1.0)])
    )
    trades = trades_df([(1_100, 100.1, 1.0, True)])
    agents = [Agent("pess", 10, -1.01, 0.005, 0.001, 0, -99.0, 1e9, f) for f in ("none", "new", "all")]
    fills, summary, _ = run(SNAP, depth, trades, agents)
    got = {a: fills.filter((pl.col("agent") == a) & pl.col("is_bid") & (pl.col("price") > 100.05)).height
           for a in range(3)}
    assert got == {0: 0, 1: 1, 2: 1}
    assert summary.sort("agent")["strategy"].to_list() == ["off0|nosig", "off0|nosig|front_new", "off0|nosig|front_all"]
