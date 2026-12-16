import numpy as np
import polars as pl
import pytest

from src.data.reconstruct import attach_trades, load_window, replay
from src.features.orderbook import add_book_features


def snapshot_rows(ts, luid, bids, asks):
    rows = [{"timestamp_ms": ts, "exchange": "binance_futures", "asset": "BTCUSDT", "side": "bid", "price": p, "quantity": q, "last_update_id": luid} for p, q in bids]
    rows += [{"timestamp_ms": ts, "exchange": "binance_futures", "asset": "BTCUSDT", "side": "ask", "price": p, "quantity": q, "last_update_id": luid} for p, q in asks]
    return rows


def depth_rows(ts, fuid, luid, levels):
    return [{"timestamp_ms": ts, "exchange_ts": ts, "exchange": "binance_futures", "asset": "BTCUSDT", "side": s,
             "price": p, "quantity": q, "first_update_id": fuid, "last_update_id": luid} for s, p, q in levels]


@pytest.fixture
def data():
    snaps = pl.DataFrame(
        snapshot_rows(1_000, 100, [(100.0, 1.0), (99.0, 2.0)], [(101.0, 1.0), (102.0, 2.0)])
        # a later snapshot that agrees with the replayed book after luid 103
        + snapshot_rows(4_500, 103, [(100.0, 3.0), (99.0, 2.0)], [(101.0, 0.5), (102.0, 2.0)])
    )
    depth = pl.DataFrame(
        depth_rows(900, 95, 99, [("bid", 100.0, 9.0)])                 # stale: before snapshot -> discarded
        + depth_rows(2_000, 100, 101, [("bid", 100.0, 3.0)])            # bid qty 1 -> 3
        + depth_rows(3_000, 102, 102, [("ask", 101.0, 0.5)])            # ask qty 1 -> 0.5
        + depth_rows(4_000, 103, 103, [("bid", 98.0, 5.0), ("bid", 98.0, 0.0)])  # add+remove in one message
        + depth_rows(5_000, 104, 104, [("ask", 101.0, 0.0)])            # best ask level removed -> 102
    )
    trades = pl.DataFrame({
        "timestamp_ms": [1_500, 2_500, 2_600, 4_800],
        "exchange_ts": [1_500, 2_500, 2_600, 4_800],
        "exchange": ["binance_futures"] * 4, "asset": ["BTCUSDT"] * 4,
        "trade_id": [1, 2, 3, 4],
        "price": [100.0, 101.0, 100.0, 101.0],
        "quantity": [0.1, 0.2, 0.3, 0.4],
        "buyer_maker": [True, False, True, False],
    })
    return snaps, depth, trades


def with_ts(df):
    return df.with_columns(pl.coalesce("exchange_ts", "timestamp_ms").alias("ts"))


def test_replay_applies_diffs_in_order(data):
    snaps, depth, _ = data
    ev, st = replay(with_ts(depth), snaps, start_ms=1_000, end_ms=10_000, max_depth=1000)
    assert st.snapshot_luid == 100
    assert ev["last_update_id"].to_list() == [101, 102, 103, 104]     # luid 99 discarded
    assert ev["bid_qty"].to_list() == [3.0, 3.0, 3.0, 3.0]
    assert ev["best_ask"].to_list() == [101.0, 101.0, 101.0, 102.0]
    assert ev["ask_qty"].to_list() == [1.0, 0.5, 0.5, 2.0]
    assert ev["bid_depth_5"].to_list() == [5.0, 5.0, 5.0, 5.0]


def test_snapshot_validation_matches(data):
    snaps, depth, _ = data
    _, st = replay(with_ts(depth), snaps, start_ms=1_000, end_ms=10_000)
    assert len(st.snapshot_checks) == 1
    c = st.snapshot_checks[0]
    assert c["best_bid_match"] and c["best_ask_match"] and c["level_match_frac"] == 1.0
    assert st.resyncs == 1


def test_snapshot_validation_detects_mismatch(data):
    snaps, depth, _ = data
    bad = depth.filter(pl.col("last_update_id") != 102)   # drop a message -> book diverges
    _, st = replay(with_ts(bad), snaps, start_ms=1_000, end_ms=10_000)
    assert not st.snapshot_checks[0]["best_ask_match"]


def test_snapshot_check_reports_pause_and_tick_diff():
    # book: bid 100 / ask 101. Feed pauses 30 s (a reconnect), the price moved meanwhile, and the
    # recorder's new snapshot shows bid 100.5 / ask 101.5.
    snaps = pl.DataFrame(
        snapshot_rows(1_000, 100, [(100.0, 1.0)], [(101.0, 1.0)])
        + snapshot_rows(32_000, 102, [(100.5, 1.0)], [(101.5, 1.0)])
    )
    depth = pl.DataFrame(
        depth_rows(1_500, 101, 101, [("bid", 100.0, 2.0)])
        + depth_rows(32_100, 103, 103, [("bid", 100.5, 3.0)])
    )
    _, st = replay(with_ts(depth), snaps, start_ms=1_000, end_ms=40_000)
    c = st.snapshot_checks[0]
    assert c["pause_ms"] == 30_500 and c["max_gap_ms"] is None
    assert c["bid_diff_ticks"] == -5 and c["ask_diff_ticks"] == -5
    assert st.gaps_over_1s == 1
    text = st.summary()
    assert "after a feed pause" in text and "no pause" not in text
    assert c["touch_px_match"] is False

    # trades just before the snapshot already printed at the snapshot's prices -> our book was stale
    from src.data.reconstruct import annotate_checks_with_trades
    trades = pl.DataFrame({"timestamp_ms": [1_200, 31_900], "price": [100.0, 101.0]})
    annotate_checks_with_trades(st.snapshot_checks, trades)
    assert c["trade_vs_ours"] == 5 and c["trade_vs_snap"] == 0 and c["verdict"] == "our book stale"
    assert "our book stale" in st.summary()


def test_window_start_warmup(data):
    snaps, depth, _ = data
    ev, st = replay(with_ts(depth), snaps, start_ms=2_500, end_ms=10_000)
    assert st.warmup_messages == 1
    assert ev["ts"].min() >= 2_500


def test_trades_and_features(data):
    snaps, depth, trades = data
    ev, _ = replay(with_ts(depth), snaps, start_ms=1_000, end_ms=10_000)
    ev = attach_trades(ev, with_ts(trades))
    # event ts: 2000, 3000, 4000, 5000. Trade at 1500 is before the first event -> dropped.
    assert ev["buy_volume"].to_list() == [0.0, 0.2, 0.0, 0.4]
    assert ev["sell_volume"].to_list() == [0.0, 0.3, 0.0, 0.0]
    ev = add_book_features(ev, trade_window_ms=1000)
    assert ev["mid_price"].to_list() == [100.5, 100.5, 100.5, 101.0]
    assert ev["spread"].to_list() == [1.0, 1.0, 1.0, 2.0]
    # OFI step 1: bid qty 1 -> 3 at same price => +3 - 1 = +2
    # OFI step 2: ask qty fell 1.0 -> 0.5 at same price => -(0.5) + 1.0 = +0.5
    # OFI step 4: best ask moved up 101 -> 102: + qa_prev(0.5) ; bid unchanged: 3-3 = 0
    assert ev["ofi"].to_list() == [2.0, 0.5, 0.0, 0.5]
    np.testing.assert_allclose(ev["trade_imbalance"].to_numpy(), [0.0, (0.2 - 0.3) / 0.5, 0.0, 1.0])


def test_load_window_from_disk(tmp_path, data):
    snaps, depth, trades = data
    for name, df in [("snapshots", snaps), ("depth", depth), ("trades", trades)]:
        d = tmp_path / name / "binance_futures" / "BTCUSDT"
        d.mkdir(parents=True)
        df.write_parquet(d / "2026-09.parquet")
    s, d, t = load_window(2_000, 10_000, root=tmp_path)
    assert s["last_update_id"].unique().sort().to_list() == [100, 103]
    assert d["last_update_id"].min() == 101
    ev, st = replay(d, s, 2_000, 10_000)
    assert ev.height == 4


def test_chunked_feed_and_sampling_match_single_pass(data):
    from src.data.reconstruct import Replayer
    snaps, depth, _ = data
    d = with_ts(depth)
    full, _ = replay(d, snaps, 1_000, 10_000)
    r = Replayer(snaps, 1_000, 10_000)
    r.feed(d.filter(pl.col("ts") < 3_500))
    r.feed(d.filter(pl.col("ts") >= 3_500))
    chunked, st = r.finish()
    assert chunked.equals(full)
    assert st.resyncs == 1
    # 2-second buckets: [2000,3000] -> bucket 1, [4000,5000] -> bucket 2; OFI summed within buckets
    sampled, _ = replay(d, snaps, 1_000, 10_000, sample_ms=2_000)
    assert sampled["ts"].to_list() == [3_000, 5_000]
    assert sampled["ofi"].to_list() == [2.5, 0.5]
    assert sampled["n_messages"].to_list() == [2, 2]


def test_trade_consistency(data):
    from src.data.reconstruct import trade_consistency
    snaps, depth, trades = data
    ev, _ = replay(with_ts(depth), snaps, 1_000, 10_000)
    c = trade_consistency(ev, with_ts(trades))
    # trades at 2500 (buy @101 vs ask 101: ok), 2600 (sell @100 vs bid 100: ok), 4800 (buy @101 vs ask 101: ok)
    assert c["trades_checked"] == 3
    assert c["buys_at_or_above_ask"] == 1.0 and c["sells_at_or_below_bid"] == 1.0
