"""When was each real maker order placed? Worked out backwards from the history of its price level.

L2 data shows only the total size at each price. Each level keeps its queue as "segments": when the
size goes up, someone joined the back at that moment. A segment remembers when it joined, how much was
ahead of it, and how far its price was from the best price then.

Trades at a price take from the front of the queue. Any other decrease is a cancel, at an unknown spot:
    pess = cancels come from the back, so the queue moves only with trades and a filled order was placed EARLY;
    opt  = cancels come from the front, so the same fill could come from an order placed LATER.
The real placement lies between the two.

For each trade print, the maker is the segment at the front of the queue, which gives placement time,
BTC ahead at placement and distance from the best price (0 = joined it, 1 = one tick behind,
-1 = created a new best price). Segments from a snapshot or resync have t_place = -1 (unknown).

    from src.fast.level_history import day_placements
    df = day_placements(date(2026, 1, 1), "tardis")"""
from __future__ import annotations

import time
from datetime import date

import numpy as np
import polars as pl
from numba import njit

from src.config import TICK
from src.data.process_day import HOUR
from src.data.reconstruct import split_snapshots
from src.fast.process_day import day_inputs

EPS = 1e-9
NRULE = 2                 # 0 = pess, 1 = opt
# state vector
S_BB, S_BA, S_K, S_FREE0, S_FREE1, S_USED0, S_USED1, S_PEAK, S_NOUT, S_FULL, S_SIZE = range(11)


@njit(cache=True)
def _alloc(r, S, s_next):
    f = S[S_FREE0 + r]
    if f < 0:
        S[S_FULL] = 1
        return -1
    S[S_FREE0 + r] = s_next[r, f]
    S[S_USED0 + r] += 1
    if S[S_USED0 + r] > S[S_PEAK]:
        S[S_PEAK] = S[S_USED0 + r]
    return f


@njit(cache=True)
def _free(r, i, S, s_next):
    s_next[r, i] = S[S_FREE0 + r]
    S[S_FREE0 + r] = i
    S[S_USED0 + r] -= 1


@njit(cache=True)
def _pop_front(r, lv, lab, head, tail, S, s_hi, s_next):
    """Drops front segments that are fully used up (hi <= lab)."""
    h = head[r, lv]
    while h >= 0 and s_hi[r, h] <= lab + EPS:
        nx = s_next[r, h]
        _free(r, h, S, s_next)
        h = nx
    head[r, lv] = h
    if h < 0:
        tail[r, lv] = -1


@njit(cache=True)
def _best_dist(lv, nlev, bb, ba):
    """Ticks behind the best price on that side, before the update (-1 = improves it)."""
    if lv < nlev:                     # bid
        if bb < 0:
            return -1
        return bb - lv if lv <= bb else -1
    i = lv - nlev
    if ba < 0:
        return -1
    return i - ba if i >= ba else -1


@njit(cache=True)
def _set_level(lv, q, t, unknown, nlev, Q, V, D, head, tail, S,
               s_t, s_lo, s_hi, s_ahead, s_dist, s_next, birth):
    cur = Q[lv]
    dq = q - cur
    if dq > EPS:
        dist = _best_dist(lv, nlev, S[S_BB], S[S_BA])
        if cur <= EPS:
            birth[lv] = -1 if unknown else t
        for r in range(NRULE):
            base = V[lv] if r == 0 else D[lv]
            i = _alloc(r, S, s_next)
            if i < 0:
                continue
            s_t[r, i] = -1 if unknown else t
            s_lo[r, i] = base + cur
            s_hi[r, i] = base + cur + dq
            s_ahead[r, i] = cur
            s_dist[r, i] = dist
            s_next[r, i] = -1
            if tail[r, lv] >= 0:
                s_next[r, tail[r, lv]] = i
            else:
                head[r, lv] = i
            tail[r, lv] = i
    elif dq < -EPS:
        c = -dq
        # pess: a cancel removes from the back -> trim the tail to V + q
        end = V[lv] + q
        h = head[0, lv]
        prev = -1
        while h >= 0:
            if s_lo[0, h] >= end - EPS:          # this and everything after it is cancelled
                tail[0, lv] = prev
                if prev >= 0:
                    s_next[0, prev] = -1
                else:
                    head[0, lv] = -1
                while h >= 0:
                    nx = s_next[0, h]
                    _free(0, h, S, s_next)
                    h = nx
                break
            if s_hi[0, h] > end:
                s_hi[0, h] = end
            prev = h
            h = s_next[0, h]
        # opt: cancel removes from the front
        D[lv] += c
        _pop_front(1, lv, D[lv], head, tail, S, s_hi, s_next)
    Q[lv] = q
    if q <= EPS:
        Q[lv] = 0.0


@njit(cache=True)
def _fix_best(Q, nlev, S, lv):
    if lv < nlev:
        bb = S[S_BB]
        if Q[lv] > EPS and lv > bb:
            S[S_BB] = lv
        elif lv == bb and Q[lv] <= EPS:
            j = bb - 1
            while j >= 0 and Q[j] <= EPS:
                j -= 1
            S[S_BB] = j
    else:
        i = lv - nlev
        ba = S[S_BA]
        if Q[lv] > EPS and (ba < 0 or i < ba):
            S[S_BA] = i
        elif i == ba and Q[lv] <= EPS:
            j = ba + 1
            while j < nlev and Q[nlev + j] <= EPS:
                j += 1
            S[S_BA] = j if j < nlev else -1


@njit(cache=True)
def _trade(k, nlev, tr_t, tr_lv, tr_q, Q, V, D, head, tail, S, s_t, s_hi, s_ahead, s_dist, s_next, birth,
           o_status, o_tp, o_ahead, o_dist, o_birth, o_lvq):
    lv = tr_lv[k]
    v = tr_q[k]
    o_lvq[k] = Q[lv] if lv >= 0 else 0.0
    if lv < 0:
        o_status[k] = 3  # price off the grid
        return
    if Q[lv] <= EPS:
        o_status[k] = 2  # our book is empty there (lag / gap)
        return
    o_birth[k] = birth[lv]
    for r in range(NRULE):
        lab = V[lv] if r == 0 else D[lv]
        _pop_front(r, lv, lab, head, tail, S, s_hi, s_next)
        h = head[r, lv]
        if h >= 0:
            o_tp[k, r] = s_t[r, h]
            o_ahead[k, r] = s_ahead[r, h]
            o_dist[k, r] = s_dist[r, h]
    eff = min(v, Q[lv])
    o_status[k] = 0 if v <= Q[lv] + EPS else 1  # 1 = print bigger than our book shows
    V[lv] += eff
    D[lv] += eff
    Q[lv] -= eff
    for r in range(NRULE):
        _pop_front(r, lv, V[lv] if r == 0 else D[lv], head, tail, S, s_hi, s_next)
    if Q[lv] <= EPS:
        Q[lv] = 0.0
        _fix_best(Q, nlev, S, lv)


@njit(cache=True)
def run_chunk(g_start, g_end, m_ts, m_lv, m_q, unknown, nlev, tr_t, tr_lv, tr_q, Q, V, D, head, tail, S,
              s_t, s_lo, s_hi, s_ahead, s_dist, s_next, birth, o_status, o_tp, o_ahead, o_dist, o_birth, o_lvq):
    """Applies message groups, each after the trades up to its time."""
    ntr = tr_t.shape[0]
    for g in range(g_start.shape[0]):
        a, b = g_start[g], g_end[g]
        t = m_ts[b - 1]
        while S[S_K] < ntr and tr_t[S[S_K]] <= t:
            _trade(S[S_K], nlev, tr_t, tr_lv, tr_q, Q, V, D, head, tail, S, s_t, s_hi, s_ahead, s_dist, s_next,
                   birth, o_status, o_tp, o_ahead, o_dist, o_birth, o_lvq)
            S[S_K] += 1
        for j in range(a, b):
            lv = m_lv[j]
            if lv < 0:
                continue
            _set_level(lv, m_q[j], t, unknown, nlev, Q, V, D, head, tail, S, s_t, s_lo, s_hi, s_ahead, s_dist,
                       s_next, birth)
            _fix_best(Q, nlev, S, lv)


@njit(cache=True)
def finish_trades(nlev, tr_t, tr_lv, tr_q, Q, V, D, head, tail, S, s_t, s_hi, s_ahead, s_dist, s_next, birth,
                  o_status, o_tp, o_ahead, o_dist, o_birth, o_lvq, t_end):
    ntr = tr_t.shape[0]
    while S[S_K] < ntr and tr_t[S[S_K]] <= t_end:
        _trade(S[S_K], nlev, tr_t, tr_lv, tr_q, Q, V, D, head, tail, S, s_t, s_hi, s_ahead, s_dist, s_next,
               birth, o_status, o_tp, o_ahead, o_dist, o_birth, o_lvq)
        S[S_K] += 1


class LevelHistory:
    def __init__(self, trades: pl.DataFrame, lo_tick: int, hi_tick: int, pool: int = 2_000_000):
        self.base = lo_tick
        self.nlev = hi_tick - lo_tick + 1
        n2 = 2 * self.nlev
        self.Q, self.V, self.D = np.zeros(n2), np.zeros(n2), np.zeros(n2)
        self.birth = np.full(n2, -1, np.int64)
        self.head = np.full((NRULE, n2), -1, np.int32)
        self.tail = np.full((NRULE, n2), -1, np.int32)
        self.s_t = np.zeros((NRULE, pool), np.int64)
        self.s_lo = np.zeros((NRULE, pool))
        self.s_hi = np.zeros((NRULE, pool))
        self.s_ahead = np.zeros((NRULE, pool), np.float32)
        self.s_dist = np.zeros((NRULE, pool), np.int32)
        self.s_next = np.empty((NRULE, pool), np.int32)
        self.s_next[:, :-1] = np.arange(1, pool, dtype=np.int32)
        self.s_next[:, -1] = -1
        self.S = np.zeros(S_SIZE, np.int64)
        self.S[S_BB], self.S[S_BA] = -1, -1
        tr = trades.sort("ts", maintain_order=True)
        self.trades = tr
        self.tr_t = tr["ts"].to_numpy().astype(np.int64)
        sell = tr["buyer_maker"].to_numpy()
        self.tr_lv = self._lv(tr["price"].to_numpy(), sell)        # maker side: bid if the taker sold
        self.tr_q = tr["quantity"].to_numpy().astype(np.float64)
        n = len(tr)
        self.o_status = np.full(n, -1, np.int8)
        self.o_tp = np.full((n, NRULE), -1, np.int64)
        self.o_ahead = np.full((n, NRULE), np.nan, np.float32)
        self.o_dist = np.full((n, NRULE), -9, np.int32)
        self.o_birth = np.full(n, -1, np.int64)
        self.o_lvq = np.zeros(n)

    def _lv(self, px, is_bid) -> np.ndarray:
        i = np.rint(np.asarray(px, np.float64) / TICK).astype(np.int64) - self.base
        ok = (i >= 0) & (i < self.nlev)
        return np.where(ok, np.where(is_bid, i, i + self.nlev), -1).astype(np.int64)

    def _args(self):
        return (self.Q, self.V, self.D, self.head, self.tail, self.S, self.s_t, self.s_lo, self.s_hi,
                self.s_ahead, self.s_dist, self.s_next, self.birth)

    def _out(self):
        return (self.o_status, self.o_tp, self.o_ahead, self.o_dist, self.o_birth, self.o_lvq)

    def apply(self, ts, px, qty, is_bid, group, unknown: bool) -> None:
        """Applies updates; `group` ids mark messages (all rows of a message share a time)."""
        if len(ts) == 0:
            return
        lv = self._lv(px, is_bid)
        bounds = np.flatnonzero(np.diff(group)) + 1
        g0 = np.concatenate(([0], bounds)).astype(np.int64)
        g1 = np.concatenate((bounds, [len(ts)])).astype(np.int64)
        run_chunk(g0, g1, np.asarray(ts, np.int64), lv, np.asarray(qty, np.float64), unknown, self.nlev,
                  self.tr_t, self.tr_lv, self.tr_q, *self._args(), *self._out())

    def load_snapshot(self, snap: dict, t: int) -> None:
        """Sets the book to a snapshot: listed levels get their size, other levels inside its price range go to 0.
        Additions get unknown placement."""
        bp, ap = np.asarray(snap["bid_px"]), np.asarray(snap["ask_px"])
        rows = []
        for px, q, bid in ((bp, snap["bid_qty"], True), (ap, snap["ask_qty"], False)):
            if len(px) == 0:
                continue
            lv = self._lv(px, np.full(len(px), bid))
            lo, hi = lv[lv >= 0].min(), lv[lv >= 0].max()
            cur = np.flatnonzero(self.Q[lo:hi + 1] > EPS) + lo
            gone = np.setdiff1d(cur, lv)
            rows.append((gone, np.zeros(len(gone))))
            rows.append((lv[lv >= 0], np.asarray(q, float)[lv >= 0]))
        lv = np.concatenate([r[0] for r in rows]).astype(np.int64)
        q = np.concatenate([r[1] for r in rows])
        z = np.zeros(1, np.int64)
        run_chunk(z, np.array([len(lv)], np.int64), np.full(len(lv), t, np.int64), lv, q, True, self.nlev,
                  np.zeros(0, np.int64), z, np.zeros(1), *self._args(), *self._out())

    def finish(self, t_end: int) -> pl.DataFrame:
        finish_trades(self.nlev, self.tr_t, self.tr_lv, self.tr_q, self.Q, self.V, self.D, self.head, self.tail,
                      self.S, self.s_t, self.s_hi, self.s_ahead, self.s_dist, self.s_next, self.birth, *self._out(),
                      t_end)
        if self.S[S_FULL]:
            print("  note: segment pool was full at some point; some placements are missing (raise pool=)")
        tp = np.where(self.o_tp >= 0, self.o_tp, -1)
        return self.trades.with_columns(
            pl.Series("status", self.o_status),
            pl.Series("level_qty_before", self.o_lvq),
            pl.Series("level_birth", self.o_birth),
            *[pl.Series(f"t_place_{r}", tp[:, i]) for i, r in enumerate(("pess", "opt"))],
            *[pl.Series(f"ahead_place_{r}", self.o_ahead[:, i]) for i, r in enumerate(("pess", "opt"))],
            *[pl.Series(f"dist_place_{r}", self.o_dist[:, i]) for i, r in enumerate(("pess", "opt"))],
        ).with_columns([pl.when(pl.col(c) < 0).then(None).otherwise(pl.col(c)).alias(c)
                        for c in ("t_place_pess", "t_place_opt", "level_birth")])


def day_placements(d: date, source: str = "tardis", verbose: bool = True) -> pl.DataFrame:
    """Placement windows for every real trade print of day d (maker side)."""
    start_ms, end_ms, snaps, depth_lf, trades = day_inputs(d, source)
    # same trades, plus trade_id so results join to other per-trade tables
    from src.config import raw_root, table_dir
    from src.data.loader import event_time
    lf = event_time(pl.scan_parquet(table_dir("trades", root=raw_root(source)) / f"{d:%Y-%m-%d}.parquet"))
    if "trade_id" in lf.collect_schema().names():
        trades = (lf.filter((pl.col("timestamp_ms") >= start_ms - 60_000) & (pl.col("timestamp_ms") <= end_ms + 60_000))
                  .select("ts", "timestamp_ms", "trade_id", "price", "quantity", "buyer_maker").collect())
    snaps = split_snapshots(snaps)
    first = [s for s in snaps if s["ts"] <= start_ms]
    first = first[-1] if first else snaps[0]
    later = [s for s in snaps if s["luid"] > first["luid"]]
    px = trades["price"]
    lo = int(round(px.min() / TICK)) - 50_000
    hi = int(round(px.max() / TICK)) + 50_000
    lh = LevelHistory(trades.drop("timestamp_ms"), lo, hi)
    lh.S[S_K] = int(np.searchsorted(lh.tr_t, first["ts"], side="right"))   # trades before the anchor: skip
    lh.o_status[:lh.S[S_K]] = 4
    lh.load_snapshot(first, first["ts"])
    depth_lf = depth_lf.filter(pl.col("last_update_id") > first["luid"])
    h = first["ts"] - first["ts"] % HOUR
    nxt = 0
    while h <= end_ms:
        t0 = time.time()
        ch = (depth_lf.filter((pl.col("timestamp_ms") >= h) & (pl.col("timestamp_ms") < h + HOUR))
              .select("ts", "side", "price", "quantity", "last_update_id").collect()
              .filter(pl.col("ts") <= end_ms).sort("last_update_id", maintain_order=True))
        luid = ch["last_update_id"].to_numpy()
        i0 = 0
        while True:
            snap = later[nxt] if nxt < len(later) else None
            i1 = int(np.searchsorted(luid, snap["luid"], side="right")) if snap else len(luid)
            if i1 > i0:
                c = ch.slice(i0, i1 - i0)
                lh.apply(c["ts"].to_numpy(), c["price"].to_numpy(), c["quantity"].to_numpy(),
                         (c["side"] == "bid").to_numpy(), c["last_update_id"].to_numpy(), unknown=False)
            i0 = max(i0, i1)
            if snap is None or i0 >= len(luid):
                break
            lh.load_snapshot(snap, int(ch["ts"][i0 - 1]) if i0 else snap["ts"])   # resync, like the replayer
            nxt += 1
        if verbose and ch.height:
            print(f"  {h // HOUR % 24:02d}:00  {ch.height:,} rows  live segments {int(lh.S[S_USED0]):,}/"
                  f"{int(lh.S[S_USED1]):,}  ({time.time() - t0:.1f} s)")
        h += HOUR
    out = lh.finish(end_ms)
    return out.filter((pl.col("ts") >= start_ms) & (pl.col("ts") <= end_ms))
