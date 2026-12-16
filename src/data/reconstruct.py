"""Rebuilds the L2 order book event by event and writes a top-of-book event table.

Replay rules:
  1. Start from the nearest snapshot at or before the window start.
  2. Drop depth diffs with last_update_id <= the snapshot's last_update_id.
  3. Apply the rest in last_update_id order. `quantity` is the new total at that price; 0.0 removes it.
  4. Prune to the target depth after every update.
Rows that share a last_update_id are one exchange message: apply all of it, then record the book once.

Whenever a later snapshot appears, the rebuilt book is compared with it, the match is logged and the
book is resynced to it.

    python -m src.data.reconstruct --start 2026-12-12T17:20 --end 2026-12-12T18:20"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from src.book.orderbook import L2Book
from src.config import MAX_DEPTH, PROCESSED_DIR, TICK, TOP_LEVELS, raw_root
from src.data.loader import event_time, scan
from src.features.orderbook import add_book_features


@dataclass
class ReplayStats:
    snapshot_luid: int = 0
    snapshot_time_ms: int = 0
    warmup_messages: int = 0
    messages: int = 0
    rows_emitted: int = 0
    levels_pruned: int = 0
    uncross_removed: int = 0
    crossed_unresolved: int = 0
    time_gaps: list[tuple[int, int]] = field(default_factory=list)   # (ts, gap_ms) over gap_ms
    gaps_over_1s: int = 0
    snapshot_checks: list[dict] = field(default_factory=list)
    resyncs: int = 0

    def summary(self) -> str:
        checks = self.snapshot_checks
        lines = [
            f"start snapshot luid={self.snapshot_luid} at {_fmt(self.snapshot_time_ms)}",
            f"messages applied: {self.messages:,} (warm-up before window: {self.warmup_messages:,})",
            f"rows emitted: {self.rows_emitted:,}",
            f"levels pruned: {self.levels_pruned:,}",
            f"crossed-book levels removed: {self.uncross_removed:,}, unresolved crosses: {self.crossed_unresolved:,}",
            f"time gaps between messages: {self.gaps_over_1s} over 1 s, {len(self.time_gaps)} over threshold",
            f"snapshot checks: {len(checks)}, resyncs: {self.resyncs}",
        ]
        if checks:
            lines += _check_report(checks)
        return "\n".join(lines)


PAUSE_MS = 250  # feed silence before a snapshot that counts as a pause (normal spacing ~26 ms)


def _check_report(checks: list[dict], max_rows: int = 12) -> list[str]:
    """Summarises snapshot checks, split by whether the feed went quiet just before the snapshot.

    A mid-day Tardis snapshot means the recorder reconnected, and diffs sent while it was away are lost,
    so the book can be stale just before it. With trades attached (annotate_checks_with_trades) the table
    also shows whose touch the last trades agreed with."""
    def agg(cs):
        return (f"touch prices {np.mean([c['touch_px_match'] for c in cs]):.0%}, "
                f"touch prices+sizes {np.mean([c['best_bid_match'] and c['best_ask_match'] for c in cs]):.0%}, "
                f"top levels {np.mean([c['level_match_frac'] for c in cs]):.0%}")
    paused = [c for c in checks if c.get("pause_ms") is not None and c["pause_ms"] > PAUSE_MS]
    steady = [c for c in checks if c not in paused]
    out = [f"  all {len(checks)}: {agg(checks)}"]
    if paused:
        out.append(f"  {len(paused)} after a feed pause > {PAUSE_MS} ms (missed diffs possible): {agg(paused)}")
    if steady:
        out.append(f"  {len(steady)} with no pause: {agg(steady)}")
    has_tr = any("trade_vs_ours" in c for c in checks)
    out.append("  time (UTC)     pause  bid diff  ask diff  top levels" + ("   last trade vs our mid / snap mid" if has_tr else ""))
    for c in checks[:max_rows]:
        pause = "-" if c.get("pause_ms") is None else f"{c['pause_ms']:,} ms"
        line = (f"  {_fmt(c['ts'])[11:23]}  {pause:>9}  {_ticks(c['bid_diff_ticks']):>8}  "
                f"{_ticks(c['ask_diff_ticks']):>8}  {c['level_match_frac']:>10.0%}")
        if has_tr:
            line += f"   {_ticks(c.get('trade_vs_ours')):>8} / {_ticks(c.get('trade_vs_snap')):<8} {c.get('verdict', '')}"
        out.append(line)
    if len(checks) > max_rows:
        out.append(f"  ... {len(checks) - max_rows} more")
    return out


def annotate_checks_with_trades(checks: list[dict], trades: pl.DataFrame) -> None:
    """Adds where the last trade before each snapshot printed, in ticks from our mid and the snapshot's mid.

    verdict: "our book stale" if that trade is much closer to the snapshot's prices,
         "price jumped"   if it is much closer to ours,
         ""               if both are close."""
    if trades.is_empty():
        return
    t = trades.sort("timestamp_ms")
    tt, px = t["timestamp_ms"].to_numpy(), t["price"].to_numpy()
    for c in checks:
        i = np.searchsorted(tt, c["ts"], side="left") - 1
        ob, oa = c["ours_best"]
        sb, sa = c["snap_best"]
        if i < 0 or None in (ob, oa, sb, sa):
            continue
        p = float(px[i])
        c["trade_vs_ours"] = round((p - (ob + oa) / 2) / TICK)
        c["trade_vs_snap"] = round((p - (sb + sa) / 2) / TICK)
        c["trade_age_ms"] = int(c["ts"] - tt[i])
        d_o, d_s = abs(c["trade_vs_ours"]), abs(c["trade_vs_snap"])
        c["verdict"] = ("our book stale" if d_o >= 5 and d_s <= 2 else
                        "price jumped" if d_s >= 5 and d_o <= 2 else "")


def _ticks(x) -> str:
    return "-" if x is None else f"{x:+,.0f}t"


def _fmt(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "Z"


def _to_ms(s: str) -> int:
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


# ----- snapshot helpers -----
def split_snapshots(snapshots: pl.DataFrame) -> list[dict]:
    """Group long-format snapshot rows into one dict per snapshot, sorted by luid."""
    out = []
    for (luid,), g in snapshots.sort("last_update_id").group_by(["last_update_id"], maintain_order=True):
        b = g.filter(pl.col("side") == "bid")
        a = g.filter(pl.col("side") == "ask")
        out.append({
            "luid": int(luid),
            "ts": int(g["timestamp_ms"].min()),
            "bid_px": b["price"].to_numpy(), "bid_qty": b["quantity"].to_numpy(),
            "ask_px": a["price"].to_numpy(), "ask_qty": a["quantity"].to_numpy(),
        })
    return out


def compare_with_snapshot(book: L2Book, snap: dict, n: int = 20, rtol: float = 1e-9) -> dict:
    """Compare the top n levels of our book with a snapshot."""
    ref = L2Book(max_depth=None)
    ref.load_snapshot(snap["bid_px"], snap["bid_qty"], snap["ask_px"], snap["ask_qty"], snap["luid"])
    ours_b, ours_a = book.top(n)
    ref_b, ref_a = ref.top(n)

    def same(x, y):
        return len(x) == len(y) and all(abs(p1 - p2) <= rtol * max(1.0, abs(p2)) and abs(q1 - q2) <= 1e-9 + rtol * abs(q2)
                                        for (p1, q1), (p2, q2) in zip(x, y))

    matches = sum(same([o], [r]) for o, r in zip(ours_b, ref_b)) + sum(same([o], [r]) for o, r in zip(ours_a, ref_a))
    total = max(len(ref_b) + len(ref_a), 1)
    return {
        "luid": snap["luid"], "ts": snap["ts"],
        "best_bid_match": bool(ours_b[:1] and ref_b[:1] and same(ours_b[:1], ref_b[:1])),
        "best_ask_match": bool(ours_a[:1] and ref_a[:1] and same(ours_a[:1], ref_a[:1])),
        "level_match_frac": matches / total,
        "touch_px_match": bool(ours_b and ref_b and ours_a and ref_a
                               and abs(ours_b[0][0] - ref_b[0][0]) < TICK / 2 and abs(ours_a[0][0] - ref_a[0][0]) < TICK / 2),
        "ours_best": (ours_b[0][0] if ours_b else None, ours_a[0][0] if ours_a else None),
        # our touch minus the snapshot's, in ticks
        "bid_diff_ticks": round((ours_b[0][0] - ref_b[0][0]) / TICK) if ours_b and ref_b else None,
        "ask_diff_ticks": round((ours_a[0][0] - ref_a[0][0]) / TICK) if ours_a and ref_a else None,
        "snap_best": (ref_b[0][0] if ref_b else None, ref_a[0][0] if ref_a else None),
    }


# ----- core replay -----
def _ofi_step(pb0, qb0, pa0, qa0, pb, qb, pa, qa) -> float:
    """Cont-Kukanov-Stoikov OFI contribution of one top-of-book change."""
    e = 0.0
    if pb >= pb0:
        e += qb
    if pb <= pb0:
        e -= qb0
    if pa <= pa0:
        e -= qa
    if pa >= pa0:
        e += qa0
    return e


class Replayer:
    """Stateful replay, so a long period can be fed in chunks (e.g. hour by hour).

    r = Replayer(snapshots, start_ms, end_ms); r.feed(chunk1); r.feed(chunk2); events = r.finish()

    sample_ms=0 records the book after every message; sample_ms>0 records the last state in each
    sample_ms bucket, with OFI summed over every message in it."""

    COLS = ("ts", "last_update_id", "best_bid", "bid_qty", "best_ask", "ask_qty")

    def __init__(self, snapshots: pl.DataFrame, start_ms: int, end_ms: int, max_depth: int | None = MAX_DEPTH,
                 levels: int = TOP_LEVELS, resync_on_snapshot: bool = True, gap_ms: int = 5_000,
                 check_levels: int = 20, sample_ms: int = 0):
        snaps = split_snapshots(snapshots)
        if not snaps:
            raise ValueError("No snapshots available: cannot anchor the replay.")
        before = [x for x in snaps if x["ts"] <= start_ms]
        first = before[-1] if before else snaps[0]
        if first["ts"] > end_ms:
            raise ValueError("First available snapshot is after the window end.")
        self.later = [x for x in snaps if x["luid"] > first["luid"]]
        self.next_snap = 0
        self.start_ms, self.end_ms = start_ms, end_ms
        self.levels, self.resync, self.gap_ms, self.check_levels = levels, resync_on_snapshot, gap_ms, check_levels
        self.sample_ms = sample_ms
        self.stats = ReplayStats(snapshot_luid=first["luid"], snapshot_time_ms=first["ts"])
        self.book = L2Book(max_depth=max_depth)
        self.book.load_snapshot(first["bid_px"], first["bid_qty"], first["ask_px"], first["ask_qty"], first["luid"])
        self.prev_ts = None
        self.prev_local = None       # receive time of the last applied message (same clock as snapshots)
        # optional observer (e.g. the queue simulator) with
        #   before(t, is_bid, price, qty, book)  called for every message before it is applied
        #   resync(t, book)                      called after the book is reset to a snapshot
        self.hook = None
        self.max_gap_since_check = None
        self.prev_top = self._top()
        self.ofi_acc = 0.0
        self.pending = None          # last unemitted row (for sampling)
        self.cols = {k: [] for k in (*self.COLS, f"bid_depth_{levels}", f"ask_depth_{levels}", "crossed", "ofi", "n_messages")}
        self.msgs_acc = 0

    @property
    def anchor_luid(self) -> int:
        return self.stats.snapshot_luid

    def _top(self):
        (bb, bq), (ba, aq) = self.book.best_bid(), self.book.best_ask()
        return bb, bq, ba, aq

    def _check_snapshots(self, upto_luid: int, inclusive: bool) -> None:
        while self.next_snap < len(self.later):
            snap = self.later[self.next_snap]
            if not (snap["luid"] <= upto_luid if inclusive else snap["luid"] < upto_luid):
                break
            check = compare_with_snapshot(self.book, snap, self.check_levels)
            # pause_ms: time from the last applied diff to the snapshot, on the receive clock. ~26 ms is normal;
            # a long pause means a reconnect, so diffs are missing and our book is stale.
            check["pause_ms"] = None if self.prev_local is None else snap["ts"] - self.prev_local
            check["max_gap_ms"] = self.max_gap_since_check
            self.max_gap_since_check = None
            self.stats.snapshot_checks.append(check)
            if self.resync:
                self.book.load_snapshot(snap["bid_px"], snap["bid_qty"], snap["ask_px"], snap["ask_qty"], snap["luid"])
                self.stats.resyncs += 1
                if self.hook is not None:
                    self.hook.resync(snap["ts"], self.book)
                self.prev_top = self._top()
            self.next_snap += 1

    def _emit(self, row) -> None:
        for k, v in row.items():
            self.cols[k].append(v)

    def feed(self, depth: pl.DataFrame) -> None:
        """Apply one chunk of depth rows (needs ts, side, price, quantity, last_update_id)."""
        st = self.stats
        d = (depth.filter((pl.col("last_update_id") > self.anchor_luid) & (pl.col("ts") <= self.end_ms))
                  .sort("last_update_id", maintain_order=True))
        if d.is_empty():
            return
        luid = d["last_update_id"].to_numpy()
        ts = d["ts"].to_numpy()
        local = d["timestamp_ms"].to_numpy() if "timestamp_ms" in d.columns else ts
        is_bid = (d["side"] == "bid").to_numpy()
        px = d["price"].to_numpy()
        qty = d["quantity"].to_numpy()
        bounds = np.flatnonzero(np.diff(luid)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [len(luid)]))
        book, lv = self.book, self.levels

        for s, e in zip(starts, ends):
            m_luid = int(luid[s])
            self._check_snapshots(m_luid, inclusive=False)
            if book.last_update_id is not None and m_luid <= book.last_update_id:
                continue  # already covered by a snapshot

            if self.hook is not None:
                t_hook = int(ts[e - 1]) if self.prev_ts is None else max(int(ts[e - 1]), self.prev_ts)
                self.hook.before(t_hook, is_bid[s:e], px[s:e], qty[s:e], book)

            bid_touched = ask_touched = False
            for i in range(s, e):
                b = bool(is_bid[i])
                book.apply(b, float(px[i]), float(qty[i]))
                if b:
                    bid_touched = True
                else:
                    ask_touched = True
            book.last_update_id = m_luid
            removed, unresolved = book.uncross(bid_touched, ask_touched)
            st.uncross_removed += removed
            st.crossed_unresolved += int(unresolved)
            st.levels_pruned += book.prune()
            st.messages += 1

            t = int(ts[e - 1])
            if self.prev_ts is not None:
                gap = t - self.prev_ts
                if gap > self.gap_ms:
                    st.time_gaps.append((t, gap))
                if gap > 1000:
                    st.gaps_over_1s += 1
                if self.max_gap_since_check is None or gap > self.max_gap_since_check:
                    self.max_gap_since_check = gap
                t = max(t, self.prev_ts)  # keep event time monotonic in update-id order
            self.prev_ts = t
            self.prev_local = int(local[e - 1])

            top = self._top()
            self.ofi_acc += _ofi_step(*self.prev_top, *top)
            self.prev_top = top
            self.msgs_acc += 1
            if t < self.start_ms:
                st.warmup_messages += 1
                self.ofi_acc = 0.0
                self.msgs_acc = 0
                continue

            if self.sample_ms and self.pending is not None and t // self.sample_ms == self.pending["ts"] // self.sample_ms:
                # same bucket: overwrite the pending row, keep accumulating OFI
                pass
            elif self.pending is not None:
                self._emit(self.pending)
                self.ofi_acc -= self.pending["ofi"]
                self.msgs_acc -= self.pending["n_messages"]
            bd, ad = book.depth(lv)
            self.pending = {"ts": t, "last_update_id": m_luid, "best_bid": top[0], "bid_qty": top[1],
                            "best_ask": top[2], "ask_qty": top[3], f"bid_depth_{lv}": bd, f"ask_depth_{lv}": ad,
                            "crossed": book.is_crossed(), "ofi": self.ofi_acc, "n_messages": self.msgs_acc}

    def finish(self) -> tuple[pl.DataFrame, ReplayStats]:
        if self.pending is not None:
            self._emit(self.pending)
            self.pending = None
        # snapshots after the last message can still be checked (no resync)
        self.resync = False
        while (self.next_snap < len(self.later) and self.later[self.next_snap]["luid"] <= (self.book.last_update_id or 0)
               and self.later[self.next_snap]["ts"] <= self.end_ms):
            self._check_snapshots(self.later[self.next_snap]["luid"], inclusive=True)
        lv = self.levels
        events = pl.DataFrame(self.cols, schema={
            "ts": pl.Int64, "last_update_id": pl.Int64, "best_bid": pl.Float64, "bid_qty": pl.Float64,
            "best_ask": pl.Float64, "ask_qty": pl.Float64, f"bid_depth_{lv}": pl.Float64,
            f"ask_depth_{lv}": pl.Float64, "crossed": pl.Boolean, "ofi": pl.Float64, "n_messages": pl.Int64,
        })
        self.stats.rows_emitted = events.height
        return events, self.stats


def replay(depth: pl.DataFrame, snapshots: pl.DataFrame, start_ms: int, end_ms: int, **kw) -> tuple[pl.DataFrame, ReplayStats]:
    """Replay depth diffs on top of a snapshot in one go. Returns (event table, stats)."""
    r = Replayer(snapshots, start_ms, end_ms, **kw)
    r.feed(depth)
    return r.finish()


# ----- trades -----
def attach_trades(events: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Adds aggressive buy/sell volume since the previous book event.

    `buyer_maker == True` means the seller was aggressive. Each trade goes to the first book event at or after it."""
    n = events.height
    buy = np.zeros(n)
    sell = np.zeros(n)
    cnt = np.zeros(n, dtype=np.int64)
    if n and trades.height:
        ev_ts = events["ts"].to_numpy()
        tr = trades.filter((pl.col("ts") > ev_ts[0]) & (pl.col("ts") <= ev_ts[-1]))
        idx = np.searchsorted(ev_ts, tr["ts"].to_numpy(), side="left")
        q = tr["quantity"].to_numpy()
        seller_aggr = tr["buyer_maker"].to_numpy().astype(bool)
        np.add.at(buy, idx[~seller_aggr], q[~seller_aggr])
        np.add.at(sell, idx[seller_aggr], q[seller_aggr])
        np.add.at(cnt, idx, 1)
    return events.with_columns(
        pl.Series("buy_volume", buy), pl.Series("sell_volume", sell), pl.Series("n_trades", cnt))


def trade_consistency(events: pl.DataFrame, trades: pl.DataFrame) -> dict:
    """A second check that needs no extra snapshots.

    An aggressive buy must trade at or above the best ask, a sell at or below the best bid. Each trade is
    compared with the last rebuilt book before it. Book updates come in batches while trades are real time,
    so a few percent of mismatches is normal; a large or growing rate means the book drifted."""
    if events.is_empty() or trades.is_empty():
        return {"trades_checked": 0}
    ev = events.select("ts", "best_bid", "best_ask").sort("ts")
    tr = trades.select("ts", "price", "buyer_maker").sort("ts").filter(pl.col("ts") > ev["ts"][0])
    j = tr.join_asof(ev, on="ts", strategy="backward", allow_exact_matches=False)
    buy = j.filter(~pl.col("buyer_maker"))
    sell = j.filter(pl.col("buyer_maker"))
    ok_buy = (buy["price"] >= buy["best_ask"]).mean() if buy.height else float("nan")
    ok_sell = (sell["price"] <= sell["best_bid"]).mean() if sell.height else float("nan")
    inside = j.filter((pl.col("price") > pl.col("best_bid")) & (pl.col("price") < pl.col("best_ask"))).height
    return {"trades_checked": j.height, "buys_at_or_above_ask": ok_buy, "sells_at_or_below_bid": ok_sell,
            "trades_strictly_inside_spread": inside / max(j.height, 1)}


def print_trade_check(c: dict) -> None:
    if not c.get("trades_checked"):
        print("trade check: no trades")
        return
    print(f"trade check ({c['trades_checked']:,} trades): buys at/above ask {c['buys_at_or_above_ask']:.1%}, "
          f"sells at/below bid {c['sells_at_or_below_bid']:.1%}, inside spread {c['trades_strictly_inside_spread']:.2%}")


# ----- loading a window from disk -----
def load_window(start_ms: int, end_ms: int, root: Path | None = None):
    """Snapshots, depth and trades needed to rebuild [start_ms, end_ms]."""
    kw = {"root": root} if root else {}
    snap_lf = scan("snapshots", **kw)
    snap_ids = (snap_lf.group_by("last_update_id").agg(pl.col("timestamp_ms").min().alias("t"))
                       .filter(pl.col("t") <= end_ms).sort("t").collect())
    if snap_ids.is_empty():
        raise ValueError("No snapshot before the window end.")
    before = snap_ids.filter(pl.col("t") <= start_ms)
    anchor = before.row(-1, named=True) if before.height else snap_ids.row(0, named=True)
    if start_ms - anchor["t"] > 6 * 3600_000:
        print(f"note: nearest snapshot is {(start_ms - anchor['t']) / 3600_000:.1f} h before the window; "
              "warm-up replay may take a while.")
    snapshots = snap_lf.filter((pl.col("last_update_id") >= anchor["last_update_id"]) & (pl.col("timestamp_ms") <= end_ms)).collect()
    depth = (event_time(scan("depth", **kw))
             .filter((pl.col("last_update_id") > anchor["last_update_id"]) & (pl.col("timestamp_ms") <= end_ms + 60_000))
             .select("ts", "side", "price", "quantity", "first_update_id", "last_update_id").collect())
    trades = (event_time(scan("trades", **kw))
              .filter((pl.col("timestamp_ms") >= start_ms - 60_000) & (pl.col("timestamp_ms") <= end_ms + 60_000))
              .select("ts", "price", "quantity", "buyer_maker").sort("ts").collect())
    return snapshots, depth, trades


def build(start: str, end: str, out: Path | None = None, max_depth: int = MAX_DEPTH, resync: bool = True,
          trade_window_ms: int = 1000, source: str = "hf", sample_ms: int = 0) -> tuple[pl.DataFrame, ReplayStats]:
    start_ms, end_ms = _to_ms(start), _to_ms(end)
    snapshots, depth, trades = load_window(start_ms, end_ms, raw_root(source))
    print(f"loaded {depth.height:,} depth rows, {trades.height:,} trades, "
          f"{snapshots['last_update_id'].n_unique()} snapshots")
    events, stats = replay(depth, snapshots, start_ms, end_ms, max_depth=max_depth, resync_on_snapshot=resync,
                           sample_ms=sample_ms)
    events = attach_trades(events, trades)
    events = add_book_features(events, trade_window_ms=trade_window_ms)
    print_trade_check(trade_consistency(events, trades))
    if out is None:
        out = PROCESSED_DIR / source / f"book_{start.replace(':', '')}_{end.replace(':', '')}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    events.write_parquet(out)
    print(stats.summary())
    print(f"wrote {events.height:,} rows -> {out}")
    return events, stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="UTC, e.g. 2026-12-12T17:20")
    p.add_argument("--end", required=True, help="UTC, e.g. 2026-12-12T18:20")
    p.add_argument("--source", choices=["hf", "tardis"], default="hf")
    p.add_argument("--sample-ms", type=int, default=0, help="0 = a row per book update")
    p.add_argument("--out", type=Path)
    p.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    p.add_argument("--no-resync", action="store_true", help="validate against snapshots but never reset to them")
    p.add_argument("--trade-window-ms", type=int, default=1000, help="trailing window for trade imbalance")
    a = p.parse_args()
    build(a.start, a.end, a.out, a.max_depth, not a.no_resync, a.trade_window_ms, a.source, a.sample_ms)


if __name__ == "__main__":
    main()
