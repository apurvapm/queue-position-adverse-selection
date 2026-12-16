"""Trades from other venues (Tardis free days), for lead-lag tests against Binance futures.

Saved as data/raw_venues/{venue}/{YYYY-MM-DD}.parquet:
    local_ms   Tardis receive time (ms): what a trader could know, and when
    exch_ms    exchange time (ms)
    price, amount, buy (True = aggressive buyer)

    python -m src.data.tardis_venues --dates 2026-01-01 2026-09-01
    python -m src.data.tardis_venues --dates 2026-01-01 --venues binance:BTCUSDT bybit:BTCUSDT"""
from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.csv as pacsv

from src.config import DATA_DIR, TARDIS_URL
from src.data.tardis import STALL_S, _rename, _unlink

VENUES_DIR = DATA_DIR / "raw_venues"
DEFAULT = ("binance:BTCUSDT", "bybit:BTCUSDT", "okex-swap:BTC-USDT-SWAP", "coinbase:BTC-USD")
# Binance futures is already in data/raw_tardis, on the same local clock


def fetch(exchange: str, symbol: str, day: date, dest_dir: Path, data_type: str = "trades") -> Path:
    dest = dest_dir / f"{exchange}_{data_type}_{symbol}_{day:%Y-%m-%d}.csv.gz"
    if dest.exists():
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": "market-modeling-research"}
    if have:
        headers["Range"] = f"bytes={have}-"
    u = f"{TARDIS_URL}/{exchange}/{data_type}/{day:%Y/%m/%d}/{symbol}.csv.gz"
    print(f"  downloading {exchange} {data_type} {symbol} {day} ..." + (f" (resuming at {have / 1e6:,.0f} MB)" if have else ""), flush=True)
    with urllib.request.urlopen(urllib.request.Request(u, headers=headers), timeout=STALL_S) as r:
        resumed = have and r.status == 206
        cl = int(r.headers.get("Content-Length") or 0)
        total = cl + (have if resumed else 0) if cl else 0
        done = have if resumed else 0
        with open(tmp, "ab" if resumed else "wb") as f:
            t0, last = time.time(), 0.0
            while chunk := r.read1(1 << 16):
                f.write(chunk)
                done += len(chunk)
                if time.time() - last > 5:
                    print(f"\r    {done / 1e6:,.0f}" + (f"/{total / 1e6:,.0f}" if total else "") + " MB   ", end="", flush=True)
                    last = time.time()
        print()
    if total and done < total:
        raise ConnectionError(f"ended early at {done / 1e6:,.0f} of {total / 1e6:,.0f} MB")
    _rename(tmp, dest)
    return dest


def fetch_with_retry(exchange: str, symbol: str, day: date, dest_dir: Path, retries: int = 30, wait_s: float = 10) -> Path:
    err = None
    for attempt in range(1, retries + 1):
        try:
            return fetch(exchange, symbol, day, dest_dir)
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise
            err = e
            if e.code == 429:
                raise RuntimeError(f"Tardis says the free data transfer limit is reached ({e.read()[:200]!r})")
        except OSError as e:
            err = e
        print(f"    connection problem ({type(err).__name__}); retry {attempt}/{retries} in {wait_s:.0f} s", flush=True)
        time.sleep(wait_s)
    raise OSError(f"{exchange} {symbol} {day}: {err}")


def convert(csv_gz: Path, out: Path) -> Path:
    """exchange,symbol,timestamp,local_timestamp,id,side,price,amount  (timestamps in microseconds)."""
    types = {"timestamp": pa.int64(), "local_timestamp": pa.int64(), "id": pa.string(), "side": pa.string(),
             "price": pa.float64(), "amount": pa.float64()}
    tbl = pacsv.read_csv(csv_gz, convert_options=pacsv.ConvertOptions(column_types=types,
                                                                       include_columns=list(types)))
    df = (pl.from_arrow(tbl)
            .select((pl.col("local_timestamp") // 1000).alias("local_ms"), (pl.col("timestamp") // 1000).alias("exch_ms"),
                    "price", "amount", (pl.col("side") == "buy").alias("buy"))
            .sort("local_ms"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return out


def get(exchange: str, symbol: str, day: date, keep_csv: bool = False) -> Path:
    out = VENUES_DIR / exchange / f"{day:%Y-%m-%d}.parquet"
    if out.exists():
        print(f"  {exchange} {day}: already there")
        return out
    csv = fetch_with_retry(exchange, symbol, day, VENUES_DIR / "_csv")
    convert(csv, out)
    if not keep_csv:
        _unlink(csv)
    print(f"  {exchange} {day}: {pl.scan_parquet(out).select(pl.len()).collect().item():,} trades -> {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--venues", nargs="+", default=list(DEFAULT), help="exchange:symbol (Tardis names)")
    p.add_argument("--keep-csv", action="store_true")
    a = p.parse_args()
    for d in a.dates:
        for v in a.venues:
            ex, sym = v.split(":")
            try:
                get(ex, sym, date.fromisoformat(d), a.keep_csv)
            except Exception as e:  # keep going if one venue fails
                print(f"  {ex} {d}: FAILED: {e}")


if __name__ == "__main__":
    main()
