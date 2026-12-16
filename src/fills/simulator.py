"""Queue-position simulator: would a small resting limit order have filled, and when?

Every `entry_ms` (default 1 s) two shadow orders of `size` BTC (default 0.001) go to the best bid and
best ask and rest up to `horizon_ms` (default 60 s), giving a clean time-to-fill for each. They never
touch the real market, which is reasonable only for orders far smaller than the queue.

L2 shows only the total at each price. A new order joins the back: ahead = size at our price. Then:
  * trade at our price on our side, volume v: ahead -= v, and anything past ahead fills us;
  * the level shrinks with no trade (cancel c), position unknown. Rules, tracked together:
        pess   all cancels behind us     ahead unchanged
        mix    calibrated on LOBSTER     ahead -= 0.1 * c * ahead / level
        prop   spread evenly             ahead -= c * ahead / level
        opt    all in front first        ahead -= min(ahead, c)
    ahead never exceeds the level size;
  * the level grows: newcomers queue behind us;
  * trade-through (a sell below our bid, a buy above our ask): full fill ("through");
  * cross (best ask at or below our bid, or the mirror): full fill ("cross").
Fills are at our limit price; fees come later (src.models.fill). Orders that overlap a stretch where
the book lagged (src.data.book_valid) get valid = False.

    python -m src.fills.simulator --source tardis --dates 2026-11-01
    python -m src.fills.simulator --source tardis --all

Output: data/fills/{source}/orders_YYYY-MM-DD.parquet, one row per order."""
from __future__ import annotations

import argparse
import time
from collections import deque
from datetime import date, timedelta

import numpy as np
import polars as pl

from src.config import DATA_DIR, MAX_DEPTH, TICK, raw_root, table_dir
from src.data.book_valid import CONFIRM_MS, invalid_intervals, is_bad_trade, overlaps
from src.data.loader import event_time
from src.data.process_day import HOUR, available_days, day_ms
from src.data.reconstruct import Replayer

RULES = ("pess", "mix", "prop", "opt")
# mix: a cancel of c removes ALPHA * c * ahead / level from ahead (pess 0, prop 1). On LOBSTER deep-queue,
# one-tick stocks (INTC, MSFT) the unbiased value was 0.05-0.15, hence 0.1. Pess had the smallest typical
# error there and is the default.
ALPHA = {"pess": 0.0, "mix": 0.1, "prop": 1.0}
NR = len(RULES)
FILLS_DIR = DATA_DIR / "fills"


class Order:
    __slots__ = ("oid", "is_bid", "px", "t0", "ahead", "rem", "fill_t", "kind", "level0", "spread0", "opp0")

    def __init__(self, oid, is_bid, px, t0, level, size, spread, opp):
        self.oid, self.is_bid, self.px, self.t0 = oid, is_bid, px, t0
        self.ahead = [level] * NR
        self.rem = [size] * NR
        self.fill_t = [None] * NR
        self.kind = [None] * NR
        self.level0, self.spread0, self.opp0 = level, spread, opp


class QueueSim:
    """Observer for Replayer: gets every message before it is applied (see Replayer.hook)."""

    def __init__(self, trades: pl.DataFrame, start_ms: int, end_ms: int, entry_ms: int = 1_000,
                 horizon_ms: int = 60_000, size: float = 0.001):
        tr = trades.sort("ts")
        self.tr_ts = tr["ts"].to_numpy()
        self.tr_px = np.rint(tr["price"].to_numpy() / TICK).astype(np.int64)
        self.tr_qty = tr["quantity"].to_numpy()
        self.tr_sell = tr["buyer_maker"].to_numpy()  # buyer was maker -> seller aggressive -> hits bids
        self.k = int(np.searchsorted(self.tr_ts, start_ms, side="left"))
        self.start_ms, self.end_ms = start_ms, end_ms
        self.entry_ms, self.horizon_ms, self.size = entry_ms, horizon_ms, size
        self.next_entry = start_ms
        self.active: deque[Order] = deque()            # in entry-time order, for expiry
        self.levels: dict[tuple[bool, int], dict] = {}  # (is_bid, px tick) -> {"L", "pxf", "orders"}
        self.max_bid = -1                                # highest active bid price (ticks)
        self.min_ask = 1 << 62                           # lowest active ask price (ticks)
        self.records: list[dict] = []
        self.bad_trades: list[int] = []                 # confirmed: book still wrong CONFIRM_MS later
        self.pending: list[tuple[int, float, bool]] = []  # wrong-side trades waiting for the book to catch up
        self.n_candidates = 0
        self.resyncs: list[int] = []
        self.last_t = start_ms
        self.oid = 0

    # ---- order bookkeeping ----
    def _fill_all(self, o: Order, t: int, kind: str) -> None:
        for r in range(NR):
            if o.fill_t[r] is None:
                o.fill_t[r], o.kind[r], o.rem[r], o.ahead[r] = t, kind, 0.0, 0.0

    def _record(self, o: Order, t_end: int) -> None:
        rec = {"oid": o.oid, "is_bid": o.is_bid, "price": o.px * TICK, "t0": o.t0, "t_end": t_end,
               "level0": o.level0, "spread0_ticks": o.spread0, "opp_qty0": o.opp0}
        for r, name in enumerate(RULES):
            rec[f"fill_ms_{name}"] = None if o.fill_t[r] is None else o.fill_t[r] - o.t0
            rec[f"kind_{name}"] = o.kind[r]
        self.records.append(rec)

    def _remove(self, o: Order) -> None:
        key = (o.is_bid, o.px)
        lv = self.levels.get(key)
        if lv is not None:
            lv["orders"].remove(o)
            if not lv["orders"]:
                del self.levels[key]
        if o.is_bid and o.px == self.max_bid:
            self.max_bid = max((p for (b, p) in self.levels if b), default=-1)
        if not o.is_bid and o.px == self.min_ask:
            self.min_ask = min((p for (b, p) in self.levels if not b), default=1 << 62)

    def _expire(self, t: int) -> None:
        while self.active and self.active[0].t0 + self.horizon_ms < t:
            o = self.active.popleft()
            self._record(o, o.t0 + self.horizon_ms)
            self._remove(o)

    def _place(self, t: int, book) -> None:
        (bb, bq), (ba, aq) = book.best_bid(), book.best_ask()
        if not (bq > 0 and aq > 0) or bb >= ba:
            return
        spread = int(round((ba - bb) / TICK))
        for is_bid, pxf, q, opp in ((True, bb, bq, aq), (False, ba, aq, bq)):
            px = int(round(pxf / TICK))
            o = Order(self.oid, is_bid, px, t, q, self.size, spread, opp)
            self.oid += 1
            key = (is_bid, px)
            lv = self.levels.get(key)
            if lv is None:
                lv = self.levels[key] = {"L": q, "pxf": pxf, "orders": []}
            lv["orders"].append(o)
            self.active.append(o)
            if is_bid:
                self.max_bid = max(self.max_bid, px)
            else:
                self.min_ask = min(self.min_ask, px)

    # ---- events ----
    def _trade(self, i: int, book) -> None:
        t, px, v, sell = int(self.tr_ts[i]), int(self.tr_px[i]), float(self.tr_qty[i]), bool(self.tr_sell[i])
        (bb, _), (ba, _) = book.best_bid(), book.best_ask()
        if bb == bb and ba == ba and is_bad_trade(px * TICK, sell, bb, ba):
            self.pending.append((t, px * TICK, sell))
            self.n_candidates += 1
        # trade-through: a sell below our bid / a buy above our ask fills us completely
        if sell and px < self.max_bid:
            for (b, p), lv in list(self.levels.items()):
                if b and p > px:
                    for o in lv["orders"]:
                        self._fill_all(o, t, "through")
        if not sell and px > self.min_ask:
            for (b, p), lv in list(self.levels.items()):
                if not b and p < px:
                    for o in lv["orders"]:
                        self._fill_all(o, t, "through")
        # trade at our price, on our side
        lv = self.levels.get((sell, px))   # sells hit bids (is_bid=True), buys lift asks
        if lv is None:
            return
        lv["L"] = max(0.0, lv["L"] - v)
        for o in lv["orders"]:
            for r in range(NR):
                if o.fill_t[r] is not None:
                    continue
                if v <= o.ahead[r]:
                    o.ahead[r] -= v
                else:
                    o.rem[r] -= v - o.ahead[r]
                    o.ahead[r] = 0.0
                    if o.rem[r] <= 1e-12:
                        o.fill_t[r], o.kind[r], o.rem[r] = t, "queue", 0.0

    def _level_update(self, lv: dict, q: float) -> None:
        L = lv["L"]
        c = L - q                         # > 0: size left without a trade = cancels
        for o in lv["orders"]:
            a = o.ahead
            if c > 0:
                if L > 0:
                    for r in range(NR - 1):              # pess / mix / prop
                        a[r] -= ALPHA[RULES[r]] * c * a[r] / L
                a[NR - 1] -= min(a[NR - 1], c)            # optimistic
            for r in range(NR):
                if a[r] > q:
                    a[r] = q
        lv["L"] = q

    def _check_pending(self, book) -> None:
        """Wrong-side trades: drop those the book has caught up with; confirm the rest after CONFIRM_MS.
        The book passed in has been the state since self.last_t."""
        if not self.pending:
            return
        (bb, _), (ba, _) = book.best_bid(), book.best_ask()
        has_book = bb == bb and ba == ba
        keep = []
        for c in self.pending:
            if self.last_t - c[0] > CONFIRM_MS:
                self.bad_trades.append(c[0])
            elif has_book and not is_bad_trade(c[1], c[2], bb, ba):
                continue
            else:
                keep.append(c)
        self.pending = keep

    def _confirm_pending(self) -> None:
        self.bad_trades += [c[0] for c in self.pending]
        self.pending = []

    def before(self, t: int, is_bid, px, qty, book) -> None:
        # the book passed in is the state as of the previous message (self.last_t)
        self._check_pending(book)
        # 1. new orders, placed against that book; later trades can fill them
        if t >= self.next_entry:
            if self.start_ms <= self.next_entry <= self.end_ms:
                self._place(max(self.last_t, self.start_ms), book)
            self.next_entry = (t // self.entry_ms + 1) * self.entry_ms
        # 2. trades up to this message, against the old book
        n = len(self.tr_ts)
        while self.k < n and self.tr_ts[self.k] <= t:
            self._expire(int(self.tr_ts[self.k]))
            self._trade(self.k, book)
            self.k += 1
        self._expire(t)
        # 3. crossing: the other side has moved onto our price
        (bb, _), (ba, _) = book.best_bid(), book.best_ask()
        if self.max_bid >= 0 and ba == ba and int(round(ba / TICK)) <= self.max_bid:
            a = int(round(ba / TICK))
            for (b, p), lv in list(self.levels.items()):
                if b and p >= a:
                    for o in lv["orders"]:
                        self._fill_all(o, t, "cross")
        if self.min_ask < (1 << 62) and bb == bb and int(round(bb / TICK)) >= self.min_ask:
            b0 = int(round(bb / TICK))
            for (b, p), lv in list(self.levels.items()):
                if not b and p <= b0:
                    for o in lv["orders"]:
                        self._fill_all(o, t, "cross")
        # 4. this message's level changes at prices where we have orders
        if self.levels:
            for i in range(len(px)):
                lv = self.levels.get((bool(is_bid[i]), int(round(px[i] / TICK))))
                if lv is not None:
                    self._level_update(lv, float(qty[i]))
        self.last_t = t

    def resync(self, t: int, book) -> None:
        self.resyncs.append(t)
        self._confirm_pending()      # the book needed a snapshot to catch up: those trades count
        for (b, p), lv in self.levels.items():
            side = book.bids if b else book.asks
            q = float(side.get(lv["pxf"], 0.0))
            lv["L"] = q
            for o in lv["orders"]:
                o.ahead = [min(a, q) for a in o.ahead]

    def finish(self) -> pl.DataFrame:
        self._confirm_pending()
        while self.active:
            o = self.active.popleft()
            self._record(o, min(o.t0 + self.horizon_ms, self.last_t))
        schema = {"oid": pl.Int64, "is_bid": pl.Boolean, "price": pl.Float64, "t0": pl.Int64, "t_end": pl.Int64,
                  "level0": pl.Float64, "spread0_ticks": pl.Int64, "opp_qty0": pl.Float64}
        for name in RULES:
            schema[f"fill_ms_{name}"] = pl.Int64
            schema[f"kind_{name}"] = pl.Utf8
        df = pl.DataFrame(self.records, schema=schema).sort("oid")
        iv = invalid_intervals(self.bad_trades, self.resyncs)
        self.invalid_ms = int((iv[:, 1] - iv[:, 0]).sum()) if iv.size else 0
        return df.with_columns(
            pl.Series("valid", ~overlaps(df["t0"].to_numpy(), df["t_end"].to_numpy(), iv)),
            (pl.col("t_end") - pl.col("t0") >= self.horizon_ms).alias("complete"),
        )


def simulate_day(d: date, source: str = "tardis", entry_ms: int = 1_000, horizon_ms: int = 60_000,
                 size: float = 0.001, max_depth: int = MAX_DEPTH, verbose: bool = True) -> pl.DataFrame:
    """Replays one day with the queue simulator on. Same data handling as process_day."""
    root = raw_root(source)
    start_ms, end_ms = day_ms(d), day_ms(d + timedelta(days=1)) - 1
    t0 = time.time()

    def files(table: str) -> list:
        dd = table_dir(table, root=root)
        return [p for p in (dd / f"{x:%Y-%m-%d}.parquet" for x in (d - timedelta(days=1), d)) if p.exists()]

    snaps = pl.scan_parquet(files("snapshots")).filter(pl.col("timestamp_ms") <= end_ms).collect()
    ids = snaps.group_by("last_update_id").agg(pl.col("timestamp_ms").min().alias("t")).sort("t")
    before = ids.filter(pl.col("t") <= start_ms)
    anchor = (before.row(-1, named=True) if before.height else ids.row(0, named=True))["last_update_id"]
    snaps = snaps.filter(pl.col("last_update_id") >= anchor)

    trades = (event_time(pl.scan_parquet(files("trades")))
              .filter((pl.col("timestamp_ms") >= start_ms - 60_000) & (pl.col("timestamp_ms") <= end_ms + 60_000))
              .select("ts", "price", "quantity", "buyer_maker").collect())

    r = Replayer(snaps, start_ms, end_ms, max_depth=max_depth, resync_on_snapshot=True, sample_ms=1_000)
    sim = QueueSim(trades, start_ms, end_ms - horizon_ms, entry_ms, horizon_ms, size)
    r.hook = sim
    depth_lf = event_time(pl.scan_parquet(files("depth"))).filter(pl.col("last_update_id") > r.anchor_luid)
    warm_from = min(start_ms, r.stats.snapshot_time_ms)
    h = warm_from - warm_from % HOUR
    while h <= end_ms:
        chunk = (depth_lf.filter((pl.col("timestamp_ms") >= h) & (pl.col("timestamp_ms") < h + HOUR))
                 .select("ts", "timestamp_ms", "side", "price", "quantity", "last_update_id").collect())
        r.feed(chunk)
        if verbose:
            print(f"  {h // HOUR % 24:02d}:00  {len(sim.records) + len(sim.active):>8,} orders so far", flush=True)
        h += HOUR
    r.finish()
    orders = sim.finish().with_columns(pl.lit(d).alias("day"))
    if verbose:
        print(f"  stale-book check: {sim.n_candidates:,} wrong-side trades, {len(sim.bad_trades):,} not caught up "
              f"within {CONFIRM_MS / 1000:g} s, {len(sim.resyncs)} resyncs, "
              f"{sim.invalid_ms / 1000:,.0f} s of the day marked invalid")
        print(summary(orders))
        print(f"  ({time.time() - t0:,.0f} s)")
    return orders


def summary(orders: pl.DataFrame) -> str:
    ok = orders.filter(pl.col("valid") & pl.col("complete"))
    lines = [f"  {orders.height:,} orders, {ok.height:,} usable (dropped {orders.height - ok.height:,}: "
             f"book lagging or cut off at day end)"]
    for name in RULES:
        f = ok[f"fill_ms_{name}"]
        parts = [f"P(fill <= {s}s) {((f <= s * 1000) & f.is_not_null()).mean():.1%}" for s in (1, 5, 30, 60)]
        lines.append(f"  {name:>5}: " + ", ".join(parts))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["tardis", "hf"], default="tardis")
    p.add_argument("--dates", nargs="*", default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--entry-ms", type=int, default=1_000)
    p.add_argument("--horizon-s", type=int, default=60)
    p.add_argument("--size", type=float, default=0.001)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    days = available_days(a.source) if a.all else [date.fromisoformat(x) for x in a.dates]
    if not days:
        p.error("give --dates or --all")
    out_dir = FILLS_DIR / a.source
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in days:
        out = out_dir / f"orders_{d:%Y-%m-%d}.parquet"
        if out.exists() and not a.overwrite:
            print(f"{d}: already simulated ({out})")
            continue
        missing = [t for t in ("depth", "snapshots", "trades")
                   if not (table_dir(t, root=raw_root(a.source)) / f"{d:%Y-%m-%d}.parquet").exists()]
        if missing:
            print(f"{d}: raw data incomplete (missing {', '.join(missing)}), skipping")
            continue
        print(f"{d}:")
        orders = simulate_day(d, a.source, a.entry_ms, a.horizon_s * 1000, a.size)
        orders.write_parquet(out)
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
