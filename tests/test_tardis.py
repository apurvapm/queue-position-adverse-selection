import gzip
from datetime import date

import polars as pl

from src.data import tardis
from src.data.process_day import process_day
from src.config import table_dir

DAY = date(2025, 11, 1)
T0 = 1761955200000  # 2025-11-01T00:00:00Z in ms


def us(ms):
    return ms * 1000


def write_gz(path, header, rows):
    with gzip.open(path, "wt") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


BOOK_HDR = "exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount"
TRADE_HDR = "exchange,symbol,timestamp,local_timestamp,id,side,price,amount"


def book_rows():
    e, s = "binance-futures", "BTCUSDT"
    snap_t = us(T0)
    rows = [  # initial snapshot (rows may differ slightly in local timestamp)
        (e, s, snap_t, snap_t + 5, "true", "bid", 100.0, 1.0),
        (e, s, snap_t, snap_t + 6, "true", "bid", 99.0, 2.0),
        (e, s, snap_t, snap_t + 6, "true", "ask", 101.0, 1.0),
        (e, s, snap_t, snap_t + 6, "true", "ask", 102.0, 2.0),
        # message 1 (two rows, same timestamps)
        (e, s, us(T0 + 1000), us(T0 + 1000) + 7, "false", "bid", 100.0, 3.0),
        (e, s, us(T0 + 1000), us(T0 + 1000) + 7, "false", "ask", 101.0, 0.5),
        # message 2, an hour later
        (e, s, us(T0 + 3_600_500), us(T0 + 3_600_500) + 7, "false", "ask", 101.0, 0.0),
    ]
    return rows


def test_message_ids_carry_across_batches():
    import numpy as np
    carry = {"ts": -1, "lts": -1, "snap": False, "count": -1}
    ts = np.array([5, 5, 6, 6, 7])
    lts = np.array([1, 2, 3, 3, 4])
    snap = np.array([True, True, False, False, False])
    a = tardis.message_ids(ts[:3], lts[:3], snap[:3], carry)
    b = tardis.message_ids(ts[3:], lts[3:], snap[3:], carry)
    assert list(a) + list(b) == [0, 0, 1, 1, 2]


def test_convert_and_process_day(tmp_path, monkeypatch):
    book_gz = tmp_path / "book.csv.gz"
    trades_gz = tmp_path / "trades.csv.gz"
    write_gz(book_gz, BOOK_HDR, book_rows())
    write_gz(trades_gz, TRADE_HDR, [
        ("binance-futures", "BTCUSDT", us(T0 + 2000), us(T0 + 2001), 11, "sell", 100.0, 0.2),
        ("binance-futures", "BTCUSDT", us(T0 + 2050), us(T0 + 2051), 12, "buy", 101.0, 0.1),
    ])
    root = tmp_path / "raw_tardis"
    tardis.convert_book(book_gz, DAY, root)
    tardis.convert_trades(trades_gz, DAY, root)

    snaps = pl.read_parquet(table_dir("snapshots", root=root) / "2025-11-01.parquet")
    depth = pl.read_parquet(table_dir("depth", root=root) / "2025-11-01.parquet")
    trades = pl.read_parquet(table_dir("trades", root=root) / "2025-11-01.parquet")
    assert snaps.height == 4 and snaps["last_update_id"].n_unique() == 1     # one snapshot
    assert depth["last_update_id"].n_unique() == 2                           # two messages
    assert depth["last_update_id"].min() > snaps["last_update_id"][0]
    assert trades["buyer_maker"].to_list() == [True, False]

    import src.data.process_day as pdm
    monkeypatch.setattr(pdm, "raw_root", lambda source: root)
    monkeypatch.setattr(pdm, "PROCESSED_DIR", tmp_path / "processed")
    ev, st = process_day(DAY, "tardis", sample_ms=100)
    assert ev.height == 2
    assert ev["best_ask"].to_list() == [101.0, 102.0]
    assert ev["bid_qty"].to_list() == [3.0, 3.0]
    # trades between the two messages are credited to the second event
    assert ev["sell_volume"].to_list() == [0.0, 0.2] and ev["buy_volume"].to_list() == [0.0, 0.1]
    assert st.messages == 2


def test_fetch_retries_after_connection_reset(tmp_path, monkeypatch):
    calls = []

    def flaky(data_type, day, dest_dir):
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionResetError("reset by peer")
        return dest_dir / "ok.csv.gz"

    monkeypatch.setattr(tardis, "fetch", flaky)
    monkeypatch.setattr(tardis.time, "sleep", lambda s: None)
    assert tardis.fetch_with_retry("trades", DAY, tmp_path).name == "ok.csv.gz"
    assert len(calls) == 3


def test_corrupt_download_is_deleted(tmp_path, monkeypatch):
    root = tmp_path / "raw_tardis"
    csv_dir = root / "_csv"
    csv_dir.mkdir(parents=True)
    book = csv_dir / "incremental_book_L2_BTCUSDT_2025-11-01.csv.gz"
    trades = csv_dir / "trades_BTCUSDT_2025-11-01.csv.gz"
    write_gz(book, BOOK_HDR, book_rows())
    data = book.read_bytes()
    book.write_bytes(data[: len(data) // 2])          # truncated gzip
    write_gz(trades, TRADE_HDR, [("binance-futures", "BTCUSDT", us(T0), us(T0), 1, "buy", 1.0, 1.0)])
    monkeypatch.setattr(tardis, "fetch_with_retry", lambda t, d, dd: book if t.startswith("incr") else trades)
    tardis.get_day(DAY, root=root, attempts=1)
    assert not book.exists() and not trades.exists()
    assert not (table_dir("depth", root=root) / "2025-11-01.parquet").exists()


def test_diagnose_rate_hour_stats():
    from src.data.diagnose_rate import hour_stats
    depth = pl.DataFrame({
        "timestamp_ms": [1, 1, 2, 3, 4],
        "exchange_ts": [1, 1, 1, 3, 4],          # msgs 10 and 11 share an exchange ms
        "side": ["bid", "ask", "bid", "bid", "bid"],
        "price": [100.0, 100.1, 100.0, 100.0, 200.0],
        "quantity": [1.0, 2.0, 3.0, 3.0, 1.0],
        "last_update_id": [10, 10, 11, 12, 13],  # msg 12 repeats msg 11; msg 13 is far from the trade
    })
    trades = pl.DataFrame({"timestamp_ms": [0], "price": [100.0]})
    s = hour_stats(depth, trades)
    assert s["messages"] == 4 and s["rows"] == 5 and s["distinct_exchange_ms"] == 3
    assert s["msgs_same_exchange_ms_as_prev"] == 0.25
    assert s["identical_to_prev"] == 0.25
    assert s["one_sided_msgs"] == 0.75
    assert s["far_msgs"] == 0.25
