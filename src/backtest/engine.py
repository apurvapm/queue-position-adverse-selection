"""Runs many market-making agents over one replay of a day (Python side of src.backtest.kernels).

    agents = make_grid(rules=("pess", "mix", "opt"), latencies_ms=(20, 100), min_imbs=(-1.01, 0.0, 0.6))
    fills, summary, bad = run_day_frames(snaps, depth_chunks, trades, start_ms, end_ms, agents)

Each agent:
  * quotes `size` BTC at the best bid and at the best ask, at the back of the queue;
  * keeps an order while it stays at the touch, and requotes at the new touch when the touch moves;
  * offset_ticks = 1: rests one tick behind the touch, so it is already queued when the price arrives;
  * sig_c: quotes the bid only when the signal z >= sig_c, the ask only when z <= -sig_c;
  * min_imb: quotes a side only when its own queue imbalance at the touch is >= min_imb;
  * filters apply only to orders that add risk; the side that reduces the position is always quoted;
  * stops adding once |position| reaches max_pos;
  * sends and cancels take effect `latency_ms` later; post-only (an order that would trade is rejected).
Fills use the queue model of src.fills.simulator with the agent's queue rule."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import product

import numpy as np
import polars as pl

from src.config import TICK
from src.data.book_valid import CONFIRM_MS, FAR_TICKS, TOL_TICKS, invalid_intervals
from src.fast import kernels as K
from src.fast.replay import GRID, FastReplayer, _ticks
from src.fills.simulator import ALPHA, RULES

FRONTS = ("none", "new", "all")   # see kernels.A_FRONT
from src.backtest import kernels as B

KIND_NAMES = {B.KIND_QUEUE: "queue", B.KIND_THROUGH: "through", B.KIND_CROSS: "cross"}


@dataclass(frozen=True)
class Agent:
    rule: str = "pess"          # queue rule: pess / mix / prop / opt
    latency_ms: int = 20        # decision -> order (or cancel) in effect
    min_imb: float = -1.01      # quote a side only if its queue imbalance >= this (-1.01 = always)
    max_pos: float = 0.005      # BTC
    size: float = 0.001         # BTC per order
    offset_ticks: int = 0  # 0 = join the touch; 1 = one tick behind it
    sig_c: float = -99.0        # quote the bid only if model z >= sig_c, the ask only if z <= -sig_c (-99 = off)
    sweep_max: float = 1e9  # skip a side when its sweep risk ratio > this (1e9 = off)
    front: str = "none"  # idealised queue priority: none / new (first at every new touch level) / all

    @property
    def strategy(self) -> str:
        parts = [f"off{self.offset_ticks}"]
        parts.append("nosig" if self.sig_c < -50 else f"z>={self.sig_c:g}")
        if self.sweep_max < 1e8:
            parts.append(f"sw<={self.sweep_max:g}")
        if self.front != "none":
            parts.append(f"front_{self.front}")
        if self.min_imb >= -1:
            parts.append(f"imb>={self.min_imb:g}")
        return "|".join(parts)

    @property
    def name(self) -> str:
        return f"{self.rule}|{self.latency_ms}ms|{self.strategy}"


def make_grid(rules=("pess", "mix", "opt"), latencies_ms=(20, 100), min_imbs=(-1.01,),
              max_pos=0.005, size=0.001, offsets=(0, 1), sig_cs=(-99.0, 0.0, 0.5),
              sweeps=(1e9, 2.0, 1.0, 0.5), fronts=("none",)) -> list[Agent]:
    return [Agent(r, l, m, max_pos, size, k, c, w, f)
            for r, l, m, k, c, w, f in product(rules, latencies_ms, min_imbs, offsets, sig_cs, sweeps, fronts)
            if not (f != "none" and k != 0)]          # queue priority only matters when joining the touch


class Backtest:
    """Holds the arrays for all agents; plugs into BacktestReplayer."""

    def __init__(self, agents: list[Agent], trades: pl.DataFrame, max_fills: int = 5_000_000,
                 sig_ts: np.ndarray | None = None, sig_z: np.ndarray | None = None,
                 sig_rd: np.ndarray | None = None, sig_ru: np.ndarray | None = None):
        self.agents = agents
        self.sig_ts = np.zeros(0, np.int64) if sig_ts is None else np.asarray(sig_ts, np.int64)
        self.sig_z = np.zeros(0) if sig_z is None else np.nan_to_num(np.asarray(sig_z, float))
        ns = len(self.sig_ts)
        one = np.ones(ns)
        self.sig_rd = one.copy() if sig_rd is None else np.nan_to_num(np.asarray(sig_rd, float), nan=1.0)
        self.sig_ru = one.copy() if sig_ru is None else np.nan_to_num(np.asarray(sig_ru, float), nan=1.0)
        if len(self.sig_z) != ns:
            self.sig_z = np.zeros(ns)
        na = len(agents)
        self.A = np.zeros((na, B.A_P), np.int64)
        self.AF = np.zeros((na, B.AF_P))
        for i, ag in enumerate(agents):
            self.A[i, B.A_RULE] = RULES.index(ag.rule)
            self.A[i, B.A_LAT] = ag.latency_ms
            self.A[i, B.A_OFFSET] = ag.offset_ticks
            self.A[i, B.A_FRONT] = FRONTS.index(ag.front)
            self.AF[i, B.AF_SIGC] = ag.sig_c
            self.AF[i, B.AF_SWEEP] = ag.sweep_max
            self.AF[i, B.AF_ALPHA] = ALPHA.get(ag.rule, 0.0)
            self.AF[i, B.AF_MINIMB] = ag.min_imb
            self.AF[i, B.AF_MAXPOS] = ag.max_pos
            self.AF[i, B.AF_SIZE] = ag.size
        self.AS = np.zeros((na, B.AS_SIZE))
        self.AC = np.zeros((na, B.AC_SIZE), np.int64)
        no = na * B.NSLOT
        self.o_on = np.zeros(no, np.int8)
        self.o_bid = np.zeros(no, np.bool_)
        self.o_px = np.zeros(no, np.int64)
        self.o_tarr = np.zeros(no, np.int64)
        self.o_tcan = np.full(no, B.NEVER, np.int64)
        self.o_ahead = np.zeros(no)
        self.o_rem = np.zeros(no)
        self.o_L = np.zeros(no)
        self.cnt_b = np.zeros(GRID, np.int32)
        self.cnt_a = np.zeros(GRID, np.int32)
        self.f_agent = np.zeros(max_fills, np.int32)
        self.f_t = np.zeros(max_fills, np.int64)
        self.f_bid = np.zeros(max_fills, np.bool_)
        self.f_px = np.zeros(max_fills, np.int64)
        self.f_qty = np.zeros(max_fills)
        self.f_kind = np.zeros(max_fills, np.int8)
        self.G = np.zeros(B.G_SIZE, np.int64)
        tr = trades.sort("ts")
        self.tr_ts = tr["ts"].to_numpy().astype(np.int64)
        self.tr_px_ticks = _ticks(tr["price"].to_numpy())
        self.tr_qty = tr["quantity"].to_numpy().astype(np.float64)
        self.tr_sell = tr["buyer_maker"].to_numpy().astype(np.bool_)
        # stale-book bookkeeping (same arrays/logic as FastQueueSim)
        self.Q = np.zeros(K.Q_SIZE, np.int64)
        self.Q[K.Q_CONFIRM] = CONFIRM_MS
        self.bad = np.zeros(2_000_000, np.int64)
        self.pend_t = np.zeros(1 << 20, np.int64)
        self.pend_p = np.zeros(1 << 20)
        self.pend_sell = np.zeros(1 << 20, np.bool_)
        self.resyncs: list[int] = []
        self.base = None

    def attach(self, base: int, start_ms: int) -> None:
        self.base = base
        self.tr_px = self.tr_px_ticks - base
        self.G[B.G_K] = int(np.searchsorted(self.tr_ts, start_ms, side="left"))
        self.Q[K.Q_LAST_T] = start_ms

    @property
    def bad_trades(self) -> list[int]:
        return self.bad[:min(int(self.Q[K.Q_NBAD]), len(self.bad))].tolist()


class BacktestReplayer(FastReplayer):
    """FastReplayer whose message loop runs the backtest agents instead of writing book rows."""

    def __init__(self, snapshots, start_ms, end_ms, bt: Backtest, **kw):
        super().__init__(snapshots, start_ms, end_ms, sample_ms=0, **kw)
        self.bt = bt
        bt.attach(self.base, start_ms)

    def _check_one(self, snap: dict, resync: bool) -> None:
        super()._check_one(snap, resync)       # self.sim is None: book check + reload only
        if resync:
            bt = self.bt
            bt.resyncs.append(snap["ts"])
            K.confirm_pending(bt.Q, bt.bad, bt.pend_t)
            B.bt_resync(self.bq, self.aq, bt.o_on, bt.o_bid, bt.o_px, bt.o_ahead, bt.o_L)

    def _run(self, m_start, m_end, arrs) -> None:
        luid, ts, local, is_bid, pidx, qty = arrs
        b = self.bt
        B.run_bt(m_start, m_end, luid, ts, local, is_bid, pidx, qty,
                 self.bq, self.aq, self.bkb, self.bka, self.S, self.start_ms, self.end_ms, self.max_depth,
                 b.Q, TICK, TOL_TICKS, FAR_TICKS, self.base, b.tr_ts, b.tr_px, b.tr_qty, b.tr_sell, b.bad,
                 b.pend_t, b.pend_p, b.pend_sell,
                 b.G, b.A, b.AF, b.AS, b.AC, b.o_on, b.o_bid, b.o_px, b.o_tarr, b.o_tcan, b.o_ahead, b.o_rem,
                 b.o_L, b.cnt_b, b.cnt_a, b.f_agent, b.f_t, b.f_bid, b.f_px, b.f_qty, b.f_kind, b.sig_ts, b.sig_z, b.sig_rd, b.sig_ru)

    def mid(self) -> float:
        S = self.S
        if S[K.NB] == 0 or S[K.NA] == 0:
            return float("nan")
        return ((S[K.BB] + self.base) + (S[K.BA] + self.base)) * TICK / 2

    def results(self) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray]:
        """(fills, per-agent summary, invalid intervals). Call after finish()."""
        b = self.bt
        K.confirm_pending(b.Q, b.bad, b.pend_t)
        nf = int(b.G[B.G_NF])
        if nf > len(b.f_t):
            # PnL, position and counters are exact per agent; only the per-fill table is capped
            print(f"  note: {nf:,} fills > buffer {len(b.f_t):,}: the fills file keeps the first {len(b.f_t):,}; "
                  f"PnL and counts are exact, invalid_fill_share uses the kept fills only", flush=True)
            nf = len(b.f_t)
        iv = invalid_intervals(b.bad_trades, b.resyncs)
        ft = b.f_t[:nf]
        inv = np.zeros(nf, bool)
        if iv.size:
            k = np.searchsorted(iv[:, 0], ft, side="right") - 1
            inv = (k >= 0) & (ft <= iv[np.maximum(k, 0), 1])
        fills = pl.DataFrame({
            "agent": b.f_agent[:nf], "t": ft, "is_bid": b.f_bid[:nf],
            "price": (b.f_px[:nf] + self.base) * TICK, "qty": b.f_qty[:nf],
            "kind": np.array(["", *(KIND_NAMES[k] for k in (1, 2, 3))])[b.f_kind[:nf].astype(np.int64)],
            "in_invalid": inv,
        })
        mid = self.mid()
        rows = []
        for i, ag in enumerate(b.agents):
            r = asdict(ag)
            r.update(agent=i, name=ag.name, strategy=ag.strategy,
                     pos_end=float(b.AS[i, B.S_POS]), cash=float(b.AS[i, B.S_CASH]), mid_end=mid,
                     volume=float(b.AS[i, B.S_VOL]), notional=float(b.AS[i, B.S_NOTIONAL]),
                     max_abs_pos=float(b.AS[i, B.S_MAXABS]), sent=int(b.AC[i, B.C_SENT]),
                     cancels=int(b.AC[i, B.C_CANCEL]), rejects=int(b.AC[i, B.C_REJECT]),
                     fills=int(b.AC[i, B.C_FILLS]))
            rows.append(r)
        summary = pl.DataFrame(rows)
        inv_by_agent = fills.group_by("agent").agg(pl.col("in_invalid").mean().alias("invalid_fill_share"))
        summary = summary.join(inv_by_agent, on="agent", how="left").with_columns(
            pl.col("invalid_fill_share").fill_null(0.0),
            (pl.col("cash") + pl.col("pos_end") * pl.col("mid_end")).alias("pnl_gross"))
        return fills, summary, iv
