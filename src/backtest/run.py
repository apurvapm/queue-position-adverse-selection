"""Runs the market-making backtest day by day.

    python -m src.backtest.run --source tardis --all
    python -m src.backtest.run --source tardis --dates 2026-09-01 --latency 20 100 --offsets 0 1 --sig -99 0 0.5

Agents = every combination of --rules x --latency x --min-imb x --offsets x --sig x --sweep (default 72).
Writes data/backtest/{source}/{name}/summary_*.parquet (one row per agent) and fills_*.parquet.
Finished days are skipped (--overwrite redoes them). Then run src.backtest.report."""
from __future__ import annotations

import argparse
import time
from datetime import date

import polars as pl

from src.config import DATA_DIR, MAX_DEPTH, raw_root, table_dir
from src.data.process_day import available_days
from src.fast.process_day import day_inputs
from src.backtest.engine import Backtest, BacktestReplayer, make_grid
from src.backtest.signal import SignalMaker
from src.data.process_day import HOUR

BT_DIR = DATA_DIR / "backtest"


def run_day(d: date, source: str, agents, max_depth: int = MAX_DEPTH, verbose: bool = True,
            signals: SignalMaker | None = None, max_fills: int = 5_000_000):
    t0 = time.time()
    sig_ts = sig_z = sig_rd = sig_ru = None
    info = {}
    if signals is not None:
        sig_ts, sig_z, sig_rd, sig_ru, info = signals.day_signal(d)
        if verbose:
            extra = f", corr with next-1s move on this day {info['corr_test']:.3f}" if "corr_test" in info else ""
            if "auc_down" in info:
                extra += (f"; sweep classifier AUC down {info['auc_down']:.3f} (rate {info['rate_down']:.2%}),"
                          f" up {info['auc_up']:.3f} (rate {info['rate_up']:.2%})")
            print(f"  signal: models fitted on {info['train_days']} earlier day(s){extra}", flush=True)
    start_ms, end_ms, snaps, depth_lf, trades = day_inputs(d, source)
    bt = Backtest(agents, trades.drop("timestamp_ms"), sig_ts=sig_ts, sig_z=sig_z, sig_rd=sig_rd, sig_ru=sig_ru,
                  max_fills=max_fills)
    r = BacktestReplayer(snaps, start_ms, end_ms, bt, max_depth=max_depth, resync_on_snapshot=True)
    depth_lf = depth_lf.filter(pl.col("last_update_id") > r.anchor_luid)
    warm_from = min(start_ms, r.stats.snapshot_time_ms)
    h = warm_from - warm_from % HOUR
    while h <= end_ms:
        chunk = (depth_lf.filter((pl.col("timestamp_ms") >= h) & (pl.col("timestamp_ms") < h + HOUR))
                 .select("ts", "timestamp_ms", "side", "price", "quantity", "last_update_id").collect())
        r.feed(chunk)
        h += HOUR
    r.finish()
    fills, summary, iv = r.results()
    summary = summary.with_columns(pl.lit(d).alias("day"),
                                   pl.lit(int((iv[:, 1] - iv[:, 0]).sum()) if iv.size else 0).alias("invalid_ms"))
    for k in ("corr_test", "auc_down", "auc_up", "rate_down", "rate_up"):
        summary = summary.with_columns(pl.lit(info.get(k), dtype=pl.Float64).alias(k))
    fills = fills.with_columns(pl.lit(d).alias("day"))
    if verbose:
        best = summary.sort("pnl_gross", descending=True)
        print(f"  {len(agents)} agents, {fills.height:,} fills, {time.time() - t0:,.0f} s; "
              f"gross PnL (USDT, fee 0) best {best['pnl_gross'][0]:+.3f} ({best['name'][0]}), "
              f"worst {best['pnl_gross'][-1]:+.3f}")
    return fills, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["tardis", "hf"], default="tardis")
    p.add_argument("--dates", nargs="*", default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--rules", nargs="+", default=["pess", "mix", "opt"])
    p.add_argument("--latency", nargs="+", type=int, default=[20], help="ms (20 vs 100 made no difference in v1)")
    p.add_argument("--min-imb", nargs="+", type=float, default=[-1.01], help="-1.01 = no imbalance filter")
    p.add_argument("--offsets", nargs="+", type=int, default=[0, 1], help="ticks behind the touch")
    p.add_argument("--sig", nargs="+", type=float, default=[-99.0, 0.0, 0.5],
                   help="model-signal thresholds (z units); -99 = no signal filter")
    p.add_argument("--front", nargs="+", default=["none"], choices=["none", "new", "all"],
                   help="idealised queue priority (upper bound): new = first in every new touch level, all = never any queue")
    p.add_argument("--max-fills", type=int, default=5_000_000,
                   help="fills kept per day for the fills file (~30 bytes each); PnL is exact either way")
    p.add_argument("--sweep", nargs="+", type=float, default=[1e9, 2.0, 1.0, 0.5],
                   help="max sweep-risk ratio to quote a side (1e9 = no sweep filter)")
    p.add_argument("--name", default="v2", help="results go to data/backtest/{source}/{name}/")
    p.add_argument("--max-pos", type=float, default=0.005, help="BTC")
    p.add_argument("--size", type=float, default=0.001, help="BTC per order")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    agents = make_grid(a.rules, a.latency, a.min_imb, a.max_pos, a.size, a.offsets, a.sig, a.sweep, a.front)
    signals = SignalMaker(a.source) if any(c > -50 for c in a.sig) or any(w < 1e8 for w in a.sweep) else None
    print(f"{len(agents)} agents: {', '.join(ag.name for ag in agents[:4])}, ...")
    days = available_days(a.source) if a.all else [date.fromisoformat(x) for x in a.dates]
    if not days:
        p.error("give --dates or --all")
    out = BT_DIR / a.source / a.name
    out.mkdir(parents=True, exist_ok=True)
    for d in days:
        fs = out / f"summary_{d:%Y-%m-%d}.parquet"
        if fs.exists() and not a.overwrite:
            print(f"{d}: already done ({fs})")
            continue
        missing = [t for t in ("depth", "snapshots", "trades")
                   if not (table_dir(t, root=raw_root(a.source)) / f"{d:%Y-%m-%d}.parquet").exists()]
        if missing:
            print(f"{d}: raw data incomplete (missing {', '.join(missing)}), skipping")
            continue
        print(f"{d}:", flush=True)
        fills, summary = run_day(d, a.source, agents, signals=signals, max_fills=a.max_fills)
        fills.write_parquet(out / f"fills_{d:%Y-%m-%d}.parquet")
        summary.write_parquet(fs)


if __name__ == "__main__":
    main()
