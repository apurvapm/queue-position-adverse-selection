"""How good is our L2 queue-position estimate? A check on LOBSTER data, where the truth is known.

LOBSTER (Nasdaq) messages carry an order id for every event, so a real order's true place in the queue
can be followed. The same estimate the simulator uses on Binance (level sizes + trades only) runs
beside it.

Truth, for a real limit order T joining the best bid/ask:
  * ahead at submission = everything resting at that price;
  * executions at that price take from the front;
  * cancels of orders placed before T (or resting at file start) shrink ahead; later ones sit behind T.
Estimate: executions at our price reduce ahead; other decreases are cancels handled by the
pess / mix / prop / opt rules of src.fills.simulator.

Each order is followed until it executes, cancels, leaves the best price, or `max_events` pass.

    python -m src.fills.lobster_check --download AAPL MSFT INTC     # ~8 MB per ticker, HF mirror
    python -m src.fills.lobster_check
    python -m src.fills.lobster_check --ticker AAPL --max-orders 20000

Samples: 2012-06-21, AAPL/AMZN/GOOG/INTC/MSFT (Hugging Face totalorganfailure/lobster-data, or
https://lobsterdata.com/info/DataSamples.php unzipped into data/lobster/).
Message columns: time (s after midnight), type, order id, size, price (x 10000), direction.
  type: 1 new, 2 partial cancel, 3 full cancel, 4 visible exec, 5 hidden exec, 6 cross, 7 halt.
  direction: 1 = bid, -1 = ask. Book file rows are the state after the message in the same row."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from src.config import DATA_DIR

LOBSTER_DIR = DATA_DIR / "lobster"
from src.fills.simulator import ALPHA, RULES

ALPHA_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


HF_MIRROR = "totalorganfailure/lobster-data"


def download(tickers, level: int = 1, root: Path = LOBSTER_DIR) -> None:
    """Fetches the 2012-06-21 sample day for each ticker from the Hugging Face mirror."""
    from huggingface_hub import hf_hub_download
    for t in tickers:
        folder = f"LOBSTER_SampleFile_{t}_2012-06-21_{level}"
        for kind in ("message", "orderbook"):
            name = f"{folder}/{t}_2012-06-21_34200000_57600000_{kind}_{level}.csv"
            path = hf_hub_download(HF_MIRROR, name, repo_type="dataset", local_dir=root)
            print(f"  {path}")


def find_files(ticker: str | None = None, root: Path = LOBSTER_DIR) -> list[tuple[Path, Path]]:
    pairs = []
    for m in sorted(root.rglob("*_message_*.csv")):
        if ticker and not m.name.startswith(ticker + "_"):
            continue
        ob = m.with_name(m.name.replace("_message_", "_orderbook_"))
        if ob.exists():
            pairs.append((m, ob))
    return pairs


def load(message: Path, orderbook: Path) -> tuple[pl.DataFrame, np.ndarray]:
    msg = pl.read_csv(message, has_header=False, new_columns=["time", "type", "oid", "size", "price", "dir"],
                      columns=list(range(6)))
    book = pl.read_csv(orderbook, has_header=False).to_numpy()
    if book.shape[0] != msg.height:
        raise ValueError(f"{message.name}: {msg.height} messages but {book.shape[0]} book rows")
    return msg, book


def queue_profile(msg: pl.DataFrame, book: np.ndarray, tick: float = 100) -> dict:
    """How deep is this market's touch? Spread in ticks, and best bid/ask size in median trade sizes.
    LOBSTER prices are in 1/10000 USD, tick = $0.01."""
    spread = (book[:, 0] - book[:, 2]) / tick
    touch = (book[:, 1] + book[:, 3]) / 2
    ex = msg.filter(pl.col("type") == 4)["size"]
    return _profile(spread, touch, ex.to_numpy(), float(np.median(book[:, 2])) / 10_000)


def btc_profile(day: str, source: str = "tardis") -> dict:
    """Same numbers for a processed BTC day (100 ms rows) and its raw trades."""
    from src.config import PROCESSED_DIR, TICK, raw_root, table_dir
    ev = pl.read_parquet(PROCESSED_DIR / source / f"book_{day}.parquet", columns=["best_bid", "best_ask", "bid_qty", "ask_qty"])
    tr = pl.read_parquet(table_dir("trades", root=raw_root(source)) / f"{day}.parquet", columns=["quantity"])
    spread = ((ev["best_ask"] - ev["best_bid"]) / TICK).round().to_numpy()
    touch = ((ev["bid_qty"] + ev["ask_qty"]) / 2).to_numpy()
    return _profile(spread, touch, tr["quantity"].to_numpy(), float(ev["best_bid"].median()))


def _profile(spread, touch, trade_sizes, price) -> dict:
    med_trade = float(np.median(trade_sizes)) if len(trade_sizes) else float("nan")
    return {"price": price, "spread_1_tick": float(np.mean(np.round(spread) == 1)),
            "median_spread_ticks": float(np.median(spread)),
            "median_touch_size": float(np.median(touch)), "median_trade_size": med_trade,
            "touch_in_trades": float(np.median(touch)) / med_trade}


def check(msg: pl.DataFrame, book: np.ndarray, max_orders: int = 20_000, max_events: int = 2_000,
          max_scan: int = 200_000) -> pl.DataFrame:
    """Follows real orders joining the best bid/ask and compares true vs estimated queue ahead.

    One row per (tracked order, event at its level): true_ahead, est_{rule}, level size, execution flag."""
    typ = msg["type"].to_numpy()
    oid = msg["oid"].to_numpy()
    size = msg["size"].to_numpy().astype(float)
    px = msg["price"].to_numpy()
    drc = msg["dir"].to_numpy()
    n = len(typ)
    ask1, asks1, bid1, bids1 = book[:, 0], book[:, 1].astype(float), book[:, 2], book[:, 3].astype(float)

    # order id -> row it was submitted at (missing = resting at file start)
    new = np.flatnonzero(typ == 1)
    submit_row: dict[int, int] = dict(zip(oid[new].tolist(), new.tolist()))
    rows = []
    tracked = 0
    for i in range(1, n):
        if tracked >= max_orders or typ[i] != 1:
            continue
        is_bid = drc[i] == 1
        best_before = bid1[i - 1] if is_bid else ask1[i - 1]
        if px[i] != best_before:
            continue                                  # only orders joining the existing best level
        level_before = bids1[i - 1] if is_bid else asks1[i - 1]
        if level_before <= 0:
            continue
        tracked += 1
        T, my_px, my_size = int(oid[i]), px[i], size[i]
        true_ahead = level_before
        est = [level_before] * len(RULES)
        grid = np.full(len(ALPHA_GRID), float(level_before))
        L = level_before + my_size                    # level size as L2 shows it (includes our order)
        events = 0
        for j in range(i + 1, min(n, i + max_scan)):
            # is the tracked order still at the best price?
            best = bid1[j - 1] if is_bid else ask1[j - 1]
            if best != my_px:
                break
            if px[j] != my_px or (drc[j] == 1) != is_bid or typ[j] not in (1, 2, 3, 4):
                continue
            if int(oid[j]) == T and typ[j] in (2, 3, 4):
                break  # our own cancel or execution: stop
            new_L = bids1[j] if is_bid else asks1[j]
            if typ[j] == 4:                           # execution (always from the front)
                v = size[j]
                true_ahead = max(0.0, true_ahead - v)
                est = [max(0.0, a - v) for a in est]
                grid = np.maximum(0.0, grid - v)
            elif typ[j] in (2, 3):                    # cancel: ahead of us only if submitted before us
                s = submit_row.get(int(oid[j]), -1)
                if s < i:
                    true_ahead = max(0.0, true_ahead - size[j])
                c = size[j]
                others = L - my_size  # L2 shows the level with our order in it; we know our own size
                if others > 0:
                    for r, name in enumerate(RULES[:-1]):       # pess / mix / prop
                        est[r] -= ALPHA[name] * c * est[r] / others
                    grid = grid - ALPHA_GRID * c * grid / others
                est[-1] = max(0.0, est[-1] - c)                   # optimistic
            cap = max(0.0, new_L - my_size)
            est = [min(a, cap) for a in est]
            grid = np.minimum(grid, cap)
            L = new_L
            events += 1
            rows.append((T, is_bid, events, float(level_before), float(L), bool(typ[j] == 4), true_ahead, *est,
                         *((grid - true_ahead) / level_before)))
            if events >= max_events:
                break
    return pl.DataFrame(rows, schema=["order", "is_bid", "event", "level0", "level", "is_exec", "true_ahead",
                                      *[f"est_{r}" for r in RULES], *[f"err_a{a:.2f}" for a in ALPHA_GRID]],
                        orient="row")


def report(res: pl.DataFrame) -> str:
    if res.is_empty():
        return "no tracked orders"
    lines = [f"{res['order'].n_unique():,} real orders followed, {res.height:,} events at their price level"]
    norm = res.with_columns([((pl.col(f"est_{r}") - pl.col("true_ahead")) / pl.col("level0")).alias(f"err_{r}") for r in RULES])
    lines.append("error of estimated queue ahead, as a share of the queue at entry (+ = we think more is ahead):")
    for r in RULES:
        e = norm[f"err_{r}"]
        lines.append(f"  {r:>5}: mean {e.mean():+.3f}   mean |err| {e.abs().mean():.3f}   "
                     f"within 10%: {(e.abs() <= 0.10).mean():.1%}")
    # at the order's last event: estimated vs true size still ahead
    last = norm.group_by("order").agg(pl.all().sort_by("event").last())
    g = [(a, res[f"err_a{a:.2f}"].mean(), res[f"err_a{a:.2f}"].abs().mean()) for a in ALPHA_GRID]
    best = min(g, key=lambda x: abs(x[1]))
    lines.append(f"best alpha (share of a cancel's fair share taken from in front of us; pess=0, prop=1): "
                 f"{best[0]:.2f}  (mean error {best[1]:+.3f}, mean |err| {best[2]:.3f})")
    lines.append("at the last event seen for each order:")
    lines.append(f"  true ahead / entry queue: mean {(last['true_ahead'] / last['level0']).mean():.3f}")
    for r in RULES:
        lines.append(f"  {r:>5} ahead / entry queue: mean {(last[f'est_{r}'] / last['level0']).mean():.3f}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ticker", default=None)
    p.add_argument("--max-orders", type=int, default=20_000)
    p.add_argument("--compare-btc", default="2026-09-01", help="processed BTC day to compare queue depth with ('' to skip)")
    p.add_argument("--download", nargs="*", metavar="TICKER", help="fetch sample days first (AAPL AMZN GOOG INTC MSFT)")
    a = p.parse_args()
    if a.download:
        download(a.download)
    pairs = find_files(a.ticker)
    if not pairs:
        raise SystemExit(f"No LOBSTER files in {LOBSTER_DIR}. Run with --download AAPL first.")
    profiles = []
    for m, ob in pairs:
        print(f"== {m.name}")
        msg, book = load(m, ob)
        profiles.append({"market": m.name.split("_")[0], **queue_profile(msg, book)})
        print(report(check(msg, book, a.max_orders)))
    if a.compare_btc:
        try:
            profiles.append({"market": f"BTCUSDT {a.compare_btc}", **btc_profile(a.compare_btc)})
        except FileNotFoundError as e:
            print(f"(no BTC comparison: {e})")
    pl.Config.set_tbl_cols(-1)
    pl.Config.set_float_precision(3)
    print("\nHow deep is each market's best bid/ask?  touch_in_trades = median size at the touch / median trade size")
    print(pl.DataFrame(profiles))
    print("""
How to read it: the rule whose mean error is closest to 0 is the best default for Binance.
pessimistic should overestimate (assumes no one ahead cancels), optimistic underestimate.
"mix" uses alpha = 0.1; deep-queue stocks (INTC, MSFT) are the closest analogue to BTC.""")


if __name__ == "__main__":
    main()
