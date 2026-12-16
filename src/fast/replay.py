"""Fast drop-in versions of Replayer (src.data.reconstruct) and QueueSim (src.fills.simulator).

    r = FastReplayer(snapshots, start_ms, end_ms, sample_ms=100)
    r.sim = FastQueueSim(trades, start_ms, end_ms - 60_000)            # optional, in place of r.hook
    for chunk in hours: r.feed(chunk)
    events, stats = r.finish()
    orders = r.sim.finish()

Per-message work runs in src.fast.kernels; Python splits the stream at snapshots, runs the snapshot
checks and builds the tables. tests/test_fast.py checks the output matches the Python version exactly.

The book is a dense array over 2**21 ticks ($209,715) centred on the first snapshot's price; updates
outside it are counted as off_grid and skipped."""
from __future__ import annotations

import sys

import numpy as np
import polars as pl

from src.book.orderbook import L2Book
from src.config import MAX_DEPTH, TICK, TOP_LEVELS
from src.data.book_valid import CONFIRM_MS, FAR_TICKS, TOL_TICKS, invalid_intervals, overlaps
from src.data.reconstruct import Replayer, ReplayStats, compare_with_snapshot, split_snapshots
from src.fast import kernels as K
from src.fills.simulator import ALPHA, RULES

GRID = 1 << 21
COMPENSATED_SUM = sys.version_info >= (3, 12)   # Python's sum() of floats changed in 3.12
KIND_NAMES = {0: None, K.KIND_QUEUE: "queue", K.KIND_THROUGH: "through", K.KIND_CROSS: "cross"}


def _ticks(px) -> np.ndarray:
    return np.rint(np.asarray(px, dtype=np.float64) / TICK).astype(np.int64)


def _price(idx: np.ndarray, base: int) -> np.ndarray:
    return np.round((idx + base) * TICK, 8)


class _BookView:
    """The parts of L2Book that compare_with_snapshot and printing need."""

    def __init__(self, r: "FastReplayer"):
        self.r = r

    def top(self, n: int = 10):
        r = self.r
        bi, bqv, ai, aqv = (np.zeros(n, np.int64), np.zeros(n), np.zeros(n, np.int64), np.zeros(n))
        nb, na = K.book_top(r.bq, r.aq, r.S, n, bi, bqv, ai, aqv)
        bp, ap = _price(bi[:nb], r.base), _price(ai[:na], r.base)
        return list(zip(bp.tolist(), bqv[:nb].tolist())), list(zip(ap.tolist(), aqv[:na].tolist()))

    def best_bid(self):
        b, _ = self.top(1)
        return b[0] if b else (float("nan"), 0.0)

    def best_ask(self):
        _, a = self.top(1)
        return a[0] if a else (float("nan"), 0.0)


class FastQueueSim:
    def __init__(self, trades: pl.DataFrame, start_ms: int, end_ms: int, entry_ms: int = 1_000,
                 horizon_ms: int = 60_000, size: float = 0.001, max_orders: int | None = None,
                 fracs: tuple[float, ...] | None = None):
        """fracs: place one order per side at EACH queue position in fracs (share of the level ahead at entry:
        0 = front, 1 = back), in place of a single order at the back."""
        tr = trades.sort("ts")
        self.tr_ts = tr["ts"].to_numpy().astype(np.int64)
        self.tr_px_ticks = _ticks(tr["price"].to_numpy())
        self.tr_qty = tr["quantity"].to_numpy().astype(np.float64)
        self.tr_sell = tr["buyer_maker"].to_numpy().astype(np.bool_)
        self.start_ms, self.end_ms, self.horizon_ms = start_ms, end_ms, horizon_ms
        self.fracs = tuple(fracs) if fracs else None
        per = len(self.fracs) if self.fracs else 1
        n = max_orders or int(max(0, end_ms - start_ms) // entry_ms + 2) * 2 * per + 16
        self.Q = np.zeros(K.Q_SIZE, np.int64)
        self.Q[K.Q_NEXT] = start_ms
        self.Q[K.Q_K] = int(np.searchsorted(self.tr_ts, start_ms, side="left"))
        self.Q[K.Q_LAST_T] = start_ms
        self.Q[K.Q_ON] = 1
        self.Q[K.Q_CONFIRM] = CONFIRM_MS
        self.Q[K.Q_START], self.Q[K.Q_END] = start_ms, end_ms
        self.Q[K.Q_ENTRY], self.Q[K.Q_HORIZON] = entry_ms, horizon_ms
        self.QF = np.array([size, *(self.fracs or ())], np.float64)
        self.Q[K.Q_NFRAC] = len(self.fracs) if self.fracs else 0
        self.alpha = np.array([ALPHA[r] for r in RULES[:-1]], np.float64)
        self.o_bid = np.zeros(n, np.bool_)
        self.o_px = np.zeros(n, np.int64)
        self.o_t0 = np.zeros(n, np.int64)
        self.o_tend = np.zeros(n, np.int64)
        self.o_level0 = np.zeros(n)
        self.o_spread = np.zeros(n, np.int64)
        self.o_opp = np.zeros(n)
        self.o_ahead = np.zeros((n, K.NR))
        self.o_rem = np.zeros((n, K.NR))
        self.o_fill = np.full((n, K.NR), -1, np.int64)
        self.o_kind = np.zeros((n, K.NR), np.int8)
        self.cnt_b = np.zeros(GRID, np.int32)
        self.cnt_a = np.zeros(GRID, np.int32)
        self.L_b = np.zeros(GRID)
        self.L_a = np.zeros(GRID)
        self.bad = np.zeros(1_000_000, np.int64)
        self.pend_t = np.zeros(1 << 20, np.int64)
        self.pend_p = np.zeros(1 << 20)
        self.pend_sell = np.zeros(1 << 20, np.bool_)
        self.resyncs: list[int] = []
        self.base = 0

    def attach(self, base: int) -> None:
        self.base = base
        self.tr_px = self.tr_px_ticks - base

    @property
    def n_candidates(self) -> int:
        return int(self.Q[K.Q_NCAND])

    @property
    def bad_trades(self) -> list[int]:
        return self.bad[:min(int(self.Q[K.Q_NBAD]), len(self.bad))].tolist()

    def finish(self) -> pl.DataFrame:
        Q = self.Q
        K.confirm_pending(Q, self.bad, self.pend_t)
        for o in range(int(Q[K.Q_HEAD]), int(Q[K.Q_TAIL])):
            self.o_tend[o] = min(self.o_t0[o] + self.horizon_ms, int(Q[K.Q_LAST_T]))
        n = int(Q[K.Q_TAIL])
        cols = {"oid": np.arange(n, dtype=np.int64), "is_bid": self.o_bid[:n],
                "price": (self.o_px[:n] + self.base) * TICK,   # same as QueueSim (tick * TICK, unrounded)
                "t0": self.o_t0[:n], "t_end": self.o_tend[:n], "level0": self.o_level0[:n],
                "spread0_ticks": self.o_spread[:n], "opp_qty0": self.o_opp[:n]}
        if self.fracs:
            per = len(self.fracs)
            cols["frac"] = np.asarray(self.fracs)[np.arange(n) % per]   # orders are placed in blocks
        df = pl.DataFrame(cols)
        extra = []
        for r, name in enumerate(RULES):
            raw = pl.Series("raw", self.o_fill[:n, r])
            extra.append(pl.when(raw >= 0).then(raw - pl.col("t0")).otherwise(None).cast(pl.Int64).alias(f"fill_ms_{name}"))
            extra.append(pl.Series(f"kind_{name}", [KIND_NAMES[int(k)] for k in self.o_kind[:n, r]], pl.Utf8))
        df = df.with_columns(extra)
        iv = invalid_intervals(self.bad_trades, self.resyncs)
        self.invalid_ms = int((iv[:, 1] - iv[:, 0]).sum()) if iv.size else 0
        return df.with_columns(
            pl.Series("valid", ~overlaps(df["t0"].to_numpy(), df["t_end"].to_numpy(), iv)),
            (pl.col("t_end") - pl.col("t0") >= self.horizon_ms).alias("complete"),
        )


class FastReplayer:
    COLS = Replayer.COLS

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
        self.max_depth = max_depth or 0
        self.levels, self.resync, self.gap_ms, self.check_levels = levels, resync_on_snapshot, gap_ms, check_levels
        self.sample_ms = sample_ms
        self.stats = ReplayStats(snapshot_luid=first["luid"], snapshot_time_ms=first["ts"])
        ref = float(np.max(first["bid_px"])) if len(first["bid_px"]) else float(np.min(first["ask_px"]))
        self.base = int(round(ref / TICK)) - GRID // 2
        self.bq = np.zeros(GRID)
        self.aq = np.zeros(GRID)
        self.bkb = np.zeros(GRID >> K.BLK, np.int32)   # non-empty levels per 256-tick block
        self.bka = np.zeros(GRID >> K.BLK, np.int32)
        self.S = np.zeros(K.S_SIZE, np.int64)
        self.F = np.zeros(K.F_SIZE)
        self.S[K.NB] = 0
        self.S[K.BB], self.S[K.WB], self.S[K.BA], self.S[K.WA] = -1, GRID, GRID, -1
        self.S[K.LUID] = -1
        self._load(first)
        self.book = _BookView(self)
        self.sim: FastQueueSim | None = None
        self.parts: list[dict] = []
        self.gaps: list[tuple[int, int]] = []

    # ---- helpers ----
    @property
    def anchor_luid(self) -> int:
        return self.stats.snapshot_luid

    def _load(self, snap: dict) -> None:
        K.book_load(self.bq, self.aq, self.bkb, self.bka, self.S, _ticks(snap["bid_px"]) - self.base, np.asarray(snap["bid_qty"], float),
                    _ticks(snap["ask_px"]) - self.base, np.asarray(snap["ask_qty"], float), int(snap["luid"]),
                    self.max_depth)
        self._reset_top()

    def _reset_top(self) -> None:
        pb, qb, pa, qa = K._top4(self.bq, self.aq, self.S)
        self.F[K.TOP:K.TOP + 4] = (pb, qb, pa, qa)

    def _check_one(self, snap: dict, resync: bool) -> None:
        S = self.S
        check = compare_with_snapshot(self.book, snap, self.check_levels)
        check["pause_ms"] = None if S[K.HAS_PREV] == 0 else snap["ts"] - int(S[K.PREV_LOCAL])
        check["max_gap_ms"] = int(S[K.MAXGAP]) if S[K.HAS_MAXGAP] else None
        S[K.HAS_MAXGAP] = 0
        self.stats.snapshot_checks.append(check)
        if resync:
            self._load(snap)
            self.stats.resyncs += 1
            if self.sim is not None:
                self.sim.resyncs.append(snap["ts"])
                q = self.sim
                K.confirm_pending(q.Q, q.bad, q.pend_t)
                K.sim_resync(self.bq, self.aq, q.Q, q.o_bid, q.o_px, q.o_ahead, q.cnt_b, q.cnt_a, q.L_b, q.L_a)

    def _run(self, m_start, m_end, arrs) -> None:
        luid, ts, local, is_bid, pidx, qty = arrs
        nmax = len(m_start) + 1
        out = {"ts": np.zeros(nmax, np.int64), "last_update_id": np.zeros(nmax, np.int64),
               "best_bid": np.zeros(nmax), "bid_qty": np.zeros(nmax), "best_ask": np.zeros(nmax),
               "ask_qty": np.zeros(nmax), "bd": np.zeros(nmax), "ad": np.zeros(nmax),
               "crossed": np.zeros(nmax, np.bool_), "ofi": np.zeros(nmax), "n_messages": np.zeros(nmax, np.int64)}
        gap_t = np.zeros(nmax, np.int64)
        gap_v = np.zeros(nmax, np.int64)
        self.S[K.N_OUT] = 0
        self.S[K.N_GAPS] = 0
        q = self.sim
        if q is None:
            q = _OFF
        K.run_messages(m_start, m_end, luid, ts, local, is_bid, pidx, qty,
                       self.bq, self.aq, self.bkb, self.bka, self.S, self.F, self.start_ms, self.end_ms, self.max_depth, self.levels,
                       self.sample_ms, self.gap_ms, COMPENSATED_SUM,
                       out["ts"], out["last_update_id"], out["best_bid"], out["bid_qty"], out["best_ask"],
                       out["ask_qty"], out["bd"], out["ad"], out["crossed"], out["ofi"], out["n_messages"],
                       gap_t, gap_v,
                       q.Q, q.QF, q.alpha, TICK, TOL_TICKS, FAR_TICKS, self.base, q.tr_ts, q.tr_px, q.tr_qty,
                       q.tr_sell, q.bad, q.pend_t, q.pend_p, q.pend_sell, q.o_bid, q.o_px, q.o_t0, q.o_tend, q.o_level0, q.o_spread, q.o_opp,
                       q.o_ahead, q.o_rem, q.o_fill, q.o_kind, q.cnt_b, q.cnt_a, q.L_b, q.L_a)
        k = int(self.S[K.N_OUT])
        if k:
            self.parts.append({c: v[:k] for c, v in out.items()})
        g = int(self.S[K.N_GAPS])
        self.gaps += list(zip(gap_t[:g].tolist(), gap_v[:g].tolist()))

    # ---- public API (same as Replayer) ----
    def feed(self, depth: pl.DataFrame) -> None:
        d = (depth.filter((pl.col("last_update_id") > self.anchor_luid) & (pl.col("ts") <= self.end_ms))
                  .sort("last_update_id", maintain_order=True))
        if d.is_empty():
            return
        if self.sim is not None and not hasattr(self.sim, "tr_px"):
            self.sim.attach(self.base)
        luid = d["last_update_id"].to_numpy().astype(np.int64)
        ts = d["ts"].to_numpy().astype(np.int64)
        local = (d["timestamp_ms"] if "timestamp_ms" in d.columns else d["ts"]).to_numpy().astype(np.int64)
        is_bid = (d["side"] == "bid").to_numpy()
        pidx = _ticks(d["price"].to_numpy()) - self.base
        qty = d["quantity"].to_numpy().astype(np.float64)
        bounds = np.flatnonzero(np.diff(luid)) + 1
        starts = np.concatenate(([0], bounds)).astype(np.int64)
        ends = np.concatenate((bounds, [len(luid)])).astype(np.int64)
        m_luid = luid[starts]
        arrs = (luid, ts, local, is_bid, pidx, qty)
        g0 = 0
        while True:
            if self.next_snap < len(self.later):
                snap = self.later[self.next_snap]
                g1 = int(np.searchsorted(m_luid, snap["luid"], side="right"))   # messages with luid <= snapshot
            else:
                snap, g1 = None, len(starts)
            if g1 > g0:
                self._run(starts[g0:g1], ends[g0:g1], arrs)
            g0 = max(g0, g1)
            if snap is None or g0 >= len(starts):
                break
            # a message with luid > snapshot exists: check and resync now, like Replayer
            self._check_one(snap, self.resync)
            self.next_snap += 1

    def finish(self) -> tuple[pl.DataFrame, ReplayStats]:
        S, F = self.S, self.F
        if S[K.HAS_PENDING]:
            self.parts.append({"ts": np.array([S[K.P_TS]]), "last_update_id": np.array([S[K.P_LUID]]),
                               "best_bid": np.array([F[K.P_BB]]), "bid_qty": np.array([F[K.P_BQ]]),
                               "best_ask": np.array([F[K.P_BA]]), "ask_qty": np.array([F[K.P_AQ]]),
                               "bd": np.array([F[K.P_BD]]), "ad": np.array([F[K.P_AD]]),
                               "crossed": np.array([bool(S[K.P_CROSSED])]), "ofi": np.array([F[K.P_OFI]]),
                               "n_messages": np.array([S[K.P_NMSG]])})
            S[K.HAS_PENDING] = 0
        while (self.next_snap < len(self.later) and self.later[self.next_snap]["luid"] <= max(int(S[K.LUID]), 0)
               and self.later[self.next_snap]["ts"] <= self.end_ms):
            self._check_one(self.later[self.next_snap], resync=False)
            self.next_snap += 1
        lv = self.levels
        cat = {c: (np.concatenate([p[c] for p in self.parts]) if self.parts else np.zeros(0)) for c in
               ("ts", "last_update_id", "best_bid", "bid_qty", "best_ask", "ask_qty", "bd", "ad", "crossed", "ofi",
                "n_messages")}
        events = pl.DataFrame({
            "ts": cat["ts"].astype(np.int64), "last_update_id": cat["last_update_id"].astype(np.int64),
            "best_bid": _price(cat["best_bid"], self.base), "bid_qty": cat["bid_qty"],
            "best_ask": _price(cat["best_ask"], self.base), "ask_qty": cat["ask_qty"],
            f"bid_depth_{lv}": cat["bd"], f"ask_depth_{lv}": cat["ad"], "crossed": cat["crossed"].astype(bool),
            "ofi": cat["ofi"], "n_messages": cat["n_messages"].astype(np.int64),
        })
        st = self.stats
        st.messages, st.warmup_messages = int(S[K.MESSAGES]), int(S[K.WARMUP])
        st.levels_pruned, st.uncross_removed = int(S[K.PRUNED]), int(S[K.UNCROSS_REMOVED])
        st.crossed_unresolved, st.gaps_over_1s = int(S[K.UNRESOLVED]), int(S[K.GAPS_1S])
        st.time_gaps = self.gaps
        st.rows_emitted = events.height
        if S[K.OFF_GRID]:
            print(f"  note: {int(S[K.OFF_GRID]):,} depth rows were outside the price window and ignored")
        return events, st


class _Off:
    """Dummy simulator arrays when the queue simulation is off."""

    def __init__(self):
        self.Q = np.zeros(K.Q_SIZE, np.int64)
        self.QF = np.zeros(1)
        self.alpha = np.zeros(K.NR - 1)
        z1, zi, zb = np.zeros(1), np.zeros(1, np.int64), np.zeros(1, np.bool_)
        self.tr_ts, self.tr_px, self.tr_qty, self.tr_sell, self.bad = zi, zi, z1, zb, zi
        self.pend_t, self.pend_p, self.pend_sell = zi, z1, zb
        self.o_bid, self.o_px, self.o_t0, self.o_tend = zb, zi, zi, zi
        self.o_level0, self.o_spread, self.o_opp = z1, zi, z1
        self.o_ahead, self.o_rem = np.zeros((1, K.NR)), np.zeros((1, K.NR))
        self.o_fill, self.o_kind = np.full((1, K.NR), -1, np.int64), np.zeros((1, K.NR), np.int8)
        self.cnt_b, self.cnt_a = np.zeros(1, np.int32), np.zeros(1, np.int32)
        self.L_b, self.L_a = np.zeros(1), np.zeros(1)


_OFF = _Off()
