"""Placement of real maker orders, worked out from the history of each price level."""
import numpy as np
import polars as pl

from src.fast.level_history import LevelHistory


def _run(updates, trades):
    """updates: (t, px, qty, is_bid); trades: (t, px, qty, buyer_maker)."""
    tr = pl.DataFrame({"ts": [t[0] for t in trades], "price": [t[1] for t in trades],
                       "quantity": [t[2] for t in trades], "buyer_maker": [t[3] for t in trades]})
    lh = LevelHistory(tr, 900, 1100, pool=1000)
    lh.load_snapshot({"bid_px": np.array([99.0]), "bid_qty": np.array([5.0]),
                      "ask_px": np.array([101.0]), "ask_qty": np.array([5.0])}, 0)
    u = np.array(updates, dtype=float)
    lh.apply(u[:, 0].astype(np.int64), u[:, 1], u[:, 2], u[:, 3].astype(bool), u[:, 0].astype(np.int64), unknown=False)
    return lh.finish(10**9)


def test_cancel_rule_decides_who_was_filled():
    # best bid 100.1 from t=500; at 100.0: A adds 1 at t=1000, B adds 1 at t=2000, 1 cancelled at t=3000,
    # then a sell of 1 at t=4000 fills the front of 100.0
    out = _run([(500, 100.1, 2.0, 1), (1000, 100.0, 1.0, 1), (2000, 100.0, 2.0, 1), (3000, 100.0, 1.0, 1)],
               [(4000, 100.0, 1.0, True)])
    r = out.row(0, named=True)
    assert r["status"] == 0
    assert r["t_place_pess"] == 1000 and r["ahead_place_pess"] == 0.0    # B cancelled from the back -> A filled
    assert r["t_place_opt"] == 2000 and r["ahead_place_opt"] == 1.0      # A cancelled from the front -> B filled
    assert r["dist_place_pess"] == 1 and r["dist_place_opt"] == 1         # one tick behind the best bid 100.1
    assert r["level_birth"] == 1000


def test_trades_walk_through_the_queue_in_order():
    out = _run([(1000, 100.0, 1.0, 1), (2000, 100.0, 3.0, 1)],
               [(3000, 100.0, 0.5, True), (3001, 100.0, 1.0, True), (3002, 100.0, 1.0, True)])
    assert out["t_place_pess"].to_list() == [1000, 1000, 2000]   # A has 1.0: 0.5, then the rest + B
    assert out["dist_place_pess"].to_list() == [-1, -1, 0]       # A created the best bid, B joined it


def test_snapshot_levels_have_unknown_placement_and_empty_level_is_flagged():
    out = _run([(1000, 100.0, 1.0, 1)], [(2000, 99.0, 1.0, True), (3000, 98.0, 1.0, True)])
    a, b = out.row(0, named=True), out.row(1, named=True)
    assert a["status"] == 0 and a["t_place_pess"] is None and a["level_birth"] is None
    assert b["status"] == 2
