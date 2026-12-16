import numpy as np
import polars as pl

from src.fills.lobster_check import check, report


def make(events, book_rows):
    msg = pl.DataFrame(events, schema=["time", "type", "oid", "size", "price", "dir"], orient="row")
    return msg, np.array(book_rows, dtype=float)


def test_true_vs_estimated_queue():
    # bid level at 100: resting 300 (unknown ids), then A (100), then OUR order T (50), then B (100) behind us
    ev = [
        (0.0, 1, 1, 100, 100, 1),    # A joins: level 400
        (1.0, 1, 9, 50, 100, 1),     # T joins at the best bid: true ahead = 400
        (2.0, 1, 2, 100, 100, 1),    # B joins behind us: level 550
        (3.0, 3, 2, 100, 100, 1),    # B cancels (behind us): true ahead stays 400
        (4.0, 3, 1, 100, 100, 1),    # A cancels (ahead of us): true ahead 300
        (5.0, 4, 77, 120, 100, 1),   # execution of 120 from the front: true ahead 180
    ]
    level = [400, 450, 550, 450, 350, 230]
    book = [[101, 10, 100, L] for L in level]
    res = check(*make(ev, book))
    t = res.filter(pl.col("order") == 9).sort("event")
    assert t["true_ahead"].to_list() == [400, 400, 300, 180]
    # pessimistic never moves on cancels; optimistic takes every cancel from the front
    assert t["est_pess"].to_list() == [400, 400, 350 - 50, 230 - 50]   # capped at level minus our own size
    assert t["est_opt"].to_list() == [400, 300, 200, 80]
    # proportional: B's cancel (100 of 500 others) removes 80 from 400 -> 320; A's: 100/400 * 320 = 80 -> 240
    assert t["est_prop"].to_list() == [400, 320, 240, 120]
    # mix (alpha 0.1): 400 - 0.1*100*400/500 = 392, then capped by the level (350 - our 50), then -120
    assert t["est_mix"].to_list() == [400, 392, 300, 180]
    assert "best alpha" in report(res)


def test_queue_profile():
    from src.fills.lobster_check import queue_profile
    msg = pl.DataFrame({"type": [4, 4, 1], "size": [100, 300, 50]})
    book = np.array([[1_000_100, 1000, 1_000_000, 3000]] * 3, dtype=float)   # 1-tick spread, 2000 shares avg
    p = queue_profile(msg, book)
    assert p["spread_1_tick"] == 1.0 and p["median_trade_size"] == 200 and p["touch_in_trades"] == 10
