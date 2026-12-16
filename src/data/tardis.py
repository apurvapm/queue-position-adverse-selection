"""Downloads Tardis.dev free days (the 1st of each month) and converts them to our schema.

    https://datasets.tardis.dev/v1/binance-futures/{data_type}/YYYY/MM/DD/BTCUSDT.csv.gz

Converted in streaming batches, so a whole day never sits in RAM:
  incremental_book_L2 -> depth/ and snapshots/   (same columns as the Hugging Face data)
  trades              -> trades/
into data/raw_tardis/{table}/binance_futures/BTCUSDT/YYYY-MM-DD.parquet.

Tardis columns (timestamps in microseconds; `timestamp` = exchange, `local_timestamp` = Tardis receive):
  incremental_book_L2: exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount
  trades:              exchange,symbol,timestamp,local_timestamp,id,side,price,amount
Book `amount` is the new total at that price (0 = remove). is_snapshot rows form a full snapshot
(start of day and after reconnects).

Tardis has no Binance update ids, so consecutive rows with the same (timestamp, local_timestamp) become
one message, numbered YYYYMMDD * 1e9 + counter so ids keep rising across days.

    python -m src.data.tardis --dates 2025-11-01
    python -m src.data.tardis --from 2024-01 --to 2026-12
    python -m src.data.tardis --from 2025-01 --to 2025-12 --keep-csv"""
from __future__ import annotations

import argparse
import gzip
import http.client
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from src.config import ASSET, EXCHANGE, TARDIS_EXCHANGE, TARDIS_RAW_DIR, TARDIS_URL, table_dir

BLOCK = 64 << 20  # bytes of CSV per batch (~1M rows)
STALL_S = 45      # restart a download that has (almost) stopped moving

DEPTH_SCHEMA = pa.schema([
    ("timestamp_ms", pa.int64()), ("exchange_ts", pa.int64()), ("exchange", pa.string()), ("asset", pa.string()),
    ("side", pa.string()), ("price", pa.float64()), ("quantity", pa.float64()),
    ("first_update_id", pa.int64()), ("last_update_id", pa.int64()),
])
SNAP_SCHEMA = pa.schema([
    ("timestamp_ms", pa.int64()), ("exchange", pa.string()), ("asset", pa.string()),
    ("side", pa.string()), ("price", pa.float64()), ("quantity", pa.float64()), ("last_update_id", pa.int64()),
])
TRADE_SCHEMA = pa.schema([
    ("timestamp_ms", pa.int64()), ("exchange_ts", pa.int64()), ("exchange", pa.string()), ("asset", pa.string()),
    ("trade_id", pa.int64()), ("price", pa.float64()), ("quantity", pa.float64()), ("buyer_maker", pa.bool_()),
])


# ----- download -----
def url(data_type: str, day: date, symbol: str = ASSET) -> str:
    return f"{TARDIS_URL}/{TARDIS_EXCHANGE}/{data_type}/{day:%Y/%m/%d}/{symbol}.csv.gz"


def fetch(data_type: str, day: date, dest_dir: Path, symbol: str = ASSET) -> Path:
    dest = dest_dir / f"{data_type}_{symbol}_{day:%Y-%m-%d}.csv.gz"
    if dest.exists():
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    have = tmp.stat().st_size if tmp.exists() else 0   # resume an interrupted download
    headers = {"User-Agent": "market-modeling-research"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url(data_type, day, symbol), headers=headers)
    print(f"  downloading {data_type} {day} ..." + (f" (resuming at {have / 1e6:,.0f} MB)" if have else ""), flush=True)
    with urllib.request.urlopen(req, timeout=STALL_S) as r:
        resumed = have and r.status == 206
        mode = "ab" if resumed else "wb"
        start = have if resumed else 0
        f = open(tmp, mode)
        cl = int(r.headers.get("Content-Length") or 0)
        total = cl + start if cl else 0
        done, t0, last = start, time.time(), 0.0
        mark_bytes, mark_t = done, t0   # stall watchdog: need 256 KB every STALL_S seconds
        while chunk := r.read1(1 << 16):
            f.write(chunk)
            done += len(chunk)
            now = time.time()
            if done - mark_bytes >= 256 << 10:
                mark_bytes, mark_t = done, now
            elif now - mark_t > STALL_S:
                f.close()
                raise TimeoutError(f"download stalled at {done / 1e6:,.0f} MB")
            if now - last > 2:
                rate = (done - start) / max(now - t0, 1e-9) / 1e6
                if total:
                    eta = (total - done) / max(rate * 1e6, 1) / 60
                    msg = f"{done / 1e6:,.0f}/{total / 1e6:,.0f} MB  {rate:.1f} MB/s  ~{eta:.0f} min left"
                else:
                    msg = f"{done / 1e6:,.0f} MB  {rate:.1f} MB/s"
                print(f"\r    {msg}   ", end="", flush=True)
                last = now
        f.close()
        print()
    if total and done < total:
        # the server closed the connection early; resume on the next try
        raise ConnectionError(f"download ended early at {done / 1e6:,.0f} of {total / 1e6:,.0f} MB")
    _rename(tmp, dest)
    print(f"  got {dest.stat().st_size / 1e6:,.0f} MB")
    return dest


def _rename(src: Path, dst: Path, tries: int = 20) -> None:
    """Renames, waiting while Windows still locks the file (antivirus often does right after a download)."""
    for i in range(tries):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(3)


def fetch_with_retry(data_type: str, day: date, dest_dir: Path, retries: int = 30, wait_s: float = 10) -> Path:
    """fetch() with retries; each retry resumes from the bytes already on disk."""
    for attempt in range(1, retries + 1):
        try:
            return fetch(data_type, day, dest_dir)
        except urllib.error.HTTPError as e:
            if e.code == 416:   # partial file already complete
                part = (dest_dir / f"{data_type}_{ASSET}_{day:%Y-%m-%d}.csv.gz").with_suffix(".part")
                dest = part.with_suffix(".gz")
                _rename(part, dest)
                return dest
            if e.code < 500:
                raise
            err = e
        except (OSError, http.client.HTTPException) as e:   # connection reset, timeout, incomplete read
            err = e
        print(f"\n    connection problem ({type(err).__name__}); retry {attempt}/{retries} in {wait_s:.0f} s ...", flush=True)
        time.sleep(wait_s)
    raise OSError(f"{data_type} {day}: {err}")


# ----- convert -----
def _reader(path: Path, types: dict):
    """Yields CSV record batches from a .csv.gz and always closes the file (Windows can't delete an open file)."""
    with gzip.open(path, "rb") as fh:
        yield from pacsv.open_csv(
            fh,
            read_options=pacsv.ReadOptions(block_size=BLOCK),
            convert_options=pacsv.ConvertOptions(column_types=types, true_values=["true"], false_values=["false"]),
        )


def _unlink(p: Path, tries: int = 20) -> None:
    for i in range(tries):
        try:
            p.unlink(missing_ok=True)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(3)


def message_ids(ts: np.ndarray, lts: np.ndarray, snap: np.ndarray, carry: dict) -> np.ndarray:
    """Running message counter: a new message starts when (timestamp, local_timestamp) changes; a snapshot
    block is always one message. `carry` holds state across batches."""
    n = len(ts)
    prev_ts = np.concatenate(([carry["ts"]], ts[:-1]))
    prev_lts = np.concatenate(([carry["lts"]], lts[:-1]))
    prev_snap = np.concatenate(([carry["snap"]], snap[:-1]))
    new = np.where(snap, ~prev_snap, (ts != prev_ts) | (lts != prev_lts) | prev_snap)
    if carry["count"] < 0:          # very first row of the file
        new[0] = True
    ids = carry["count"] + np.cumsum(new)
    if n:
        carry.update(ts=ts[-1], lts=lts[-1], snap=bool(snap[-1]), count=int(ids[-1]))
    return ids


def convert_book(csv_gz: Path, day: date, root: Path = TARDIS_RAW_DIR) -> tuple[Path, Path]:
    base = int(day.strftime("%Y%m%d")) * 1_000_000_000
    depth_out = table_dir("depth", EXCHANGE, ASSET, root) / f"{day:%Y-%m-%d}.parquet"
    snap_out = table_dir("snapshots", EXCHANGE, ASSET, root) / f"{day:%Y-%m-%d}.parquet"
    for p in (depth_out, snap_out):
        p.parent.mkdir(parents=True, exist_ok=True)
    types = {"timestamp": pa.int64(), "local_timestamp": pa.int64(), "is_snapshot": pa.bool_(),
             "side": pa.string(), "price": pa.float64(), "amount": pa.float64()}
    carry = {"ts": -1, "lts": -1, "snap": False, "count": -1}
    rows = snaps = 0
    with pq.ParquetWriter(depth_out, DEPTH_SCHEMA) as dw, pq.ParquetWriter(snap_out, SNAP_SCHEMA) as sw:
        for batch in _reader(csv_gz, types):
            ts = batch.column("timestamp").to_numpy()
            lts = batch.column("local_timestamp").to_numpy()
            snap = batch.column("is_snapshot").to_numpy(zero_copy_only=False).astype(bool)
            luid = base + message_ids(ts, lts, snap, carry)
            side = batch.column("side")
            price = batch.column("price")
            qty = batch.column("amount")
            n = len(ts)
            ex = pa.array([EXCHANGE] * n)
            asset = pa.array([ASSET] * n)
            full = pa.table({
                "timestamp_ms": pa.array(lts // 1000), "exchange_ts": pa.array(ts // 1000), "exchange": ex,
                "asset": asset, "side": side, "price": price, "quantity": qty,
                "first_update_id": pa.array(luid), "last_update_id": pa.array(luid),
            })
            m = pa.array(snap)
            s_rows = full.filter(m)
            d_rows = full.filter(pc.invert(m))
            if s_rows.num_rows:
                sw.write_table(s_rows.select(SNAP_SCHEMA.names).cast(SNAP_SCHEMA))
                snaps += s_rows.num_rows
            if d_rows.num_rows:
                dw.write_table(d_rows.cast(DEPTH_SCHEMA))
                rows += d_rows.num_rows
    print(f"  book: {rows:,} depth rows, {snaps:,} snapshot rows -> {depth_out.parent.parent.parent.parent}")
    return depth_out, snap_out


def convert_trades(csv_gz: Path, day: date, root: Path = TARDIS_RAW_DIR) -> Path:
    out = table_dir("trades", EXCHANGE, ASSET, root) / f"{day:%Y-%m-%d}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    types = {"timestamp": pa.int64(), "local_timestamp": pa.int64(), "id": pa.string(),
             "side": pa.string(), "price": pa.float64(), "amount": pa.float64()}
    rows = 0
    with pq.ParquetWriter(out, TRADE_SCHEMA) as w:
        for batch in _reader(csv_gz, types):
            n = batch.num_rows
            ids = batch.column("id").to_pylist()
            tid = np.array([int(x) if x and x.isdigit() else hash(x) & 0x7FFFFFFFFFFFFFFF for x in ids], dtype=np.int64)
            side = np.array(batch.column("side").to_pylist())
            w.write_table(pa.table({
                "timestamp_ms": pa.array(batch.column("local_timestamp").to_numpy() // 1000),
                "exchange_ts": pa.array(batch.column("timestamp").to_numpy() // 1000),
                "exchange": pa.array([EXCHANGE] * n), "asset": pa.array([ASSET] * n),
                "trade_id": pa.array(tid), "price": batch.column("price"), "quantity": batch.column("amount"),
                # Tardis `side` is the aggressor; a sell aggressor means the buyer was the maker
                "buyer_maker": pa.array(side == "sell"),
            }, schema=TRADE_SCHEMA))
            rows += n
    print(f"  trades: {rows:,} rows")
    return out


def get_day(day: date, keep_csv: bool = False, root: Path = TARDIS_RAW_DIR, attempts: int = 2) -> None:
    """Downloads and converts one day. A corrupt download is deleted and fetched once more."""
    for i in range(attempts):
        if _get_day_once(day, keep_csv, root):
            return
        if i < attempts - 1:
            print(f"  re-downloading {day} ...")


def _get_day_once(day: date, keep_csv: bool, root: Path) -> bool:
    if day.day != 1:
        print(f"note: {day} is not the 1st of a month; Tardis only serves those for free (expect HTTP 401).")
    done = (table_dir("depth", EXCHANGE, ASSET, root) / f"{day:%Y-%m-%d}.parquet").exists() and \
           (table_dir("trades", EXCHANGE, ASSET, root) / f"{day:%Y-%m-%d}.parquet").exists()
    if done:
        print(f"{day}: already converted")
        return True
    print(f"{day}:")
    csv_dir = root / "_csv"
    try:
        book = fetch_with_retry("incremental_book_L2", day, csv_dir)
        trades = fetch_with_retry("trades", day, csv_dir)
    except urllib.error.HTTPError as e:
        print(f"  skipped: HTTP {e.code} ({e.reason})")
        return True
    except OSError as e:
        print(f"  gave up after repeated network errors ({e}). Run the same command again to resume.")
        return True
    outputs = [table_dir(t, EXCHANGE, ASSET, root) / f"{day:%Y-%m-%d}.parquet" for t in ("depth", "snapshots", "trades")]
    try:
        convert_book(book, day, root)
        convert_trades(trades, day, root)
    except (EOFError, OSError, pa.ArrowInvalid) as e:
        # truncated or corrupt .csv.gz: remove it and any half-written output so a rerun starts clean
        for p in (book, trades, *outputs):
            _unlink(p)
        print(f"  conversion failed ({type(e).__name__}: {e}).\n"
              f"  Deleted the downloaded files for {day}.")
        return False
    if not keep_csv:
        _unlink(book)
        _unlink(trades)
    return True


def first_days(frm: str, to: str) -> list[date]:
    y, m = map(int, frm.split("-"))
    y2, m2 = map(int, to.split("-"))
    out = []
    while (y, m) <= (y2, m2):
        out.append(date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dates", nargs="*", default=[], help="days YYYY-MM-DD (free: the 1st of a month)")
    p.add_argument("--from", dest="frm", help="first month YYYY-MM (uses the 1st of each month)")
    p.add_argument("--to", help="last month YYYY-MM")
    p.add_argument("--keep-csv", action="store_true", help="keep the downloaded .csv.gz files")
    a = p.parse_args()
    days = [date.fromisoformat(d) for d in a.dates]
    if a.frm:
        days += first_days(a.frm, a.to or a.frm)
    if not days:
        p.error("give --dates or --from/--to")
    today = date.today()
    for d in sorted(set(days)):
        if d >= today:
            continue
        get_day(d, a.keep_csv)


if __name__ == "__main__":
    main()
