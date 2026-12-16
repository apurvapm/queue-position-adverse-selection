"""The numba replay and queue simulator must give exactly the same results as the Python ones."""
import numpy as np
import polars as pl
import pytest

pytest.importorskip("numba")

from src.data.reconstruct import Replayer
from src.fast.replay import FastQueueSim, FastReplayer
from src.fills.simulator import QueueSim


def market(n_msgs=4_000, seed=0, snap_every=1_500):
    """Random BTC-like stream: one side per message, touch always set, some deep levels,
    occasional mid-stream snapshots (some of them disagreeing with the book)."""
    rng = np.random.default_rng(seed)
    mid = 1_000_000 + np.cumsum(rng.choice([-1, 0, 0, 0, 0, 0, 0, 1], n_msgs))
    ts = 1_000 + np.cumsum(rng.integers(5, 60, n_msgs))
    ts[n_msgs // 2] += 3_000                                     # a pause
    rows, snaps = [], []
    def snap(t, luid, m):
        out = [{"timestamp_ms": int(t), "side": "bid", "price": round((m - 1 - k) * 0.1, 1), "quantity": float(1 + k % 3),
                "last_update_id": luid} for k in range(40)]
        return out + [{"timestamp_ms": int(t), "side": "ask", "price": round((m + k) * 0.1, 1), "quantity": float(1 + k % 2),
                       "last_update_id": luid} for k in range(40)]
    snaps += snap(0, 100, mid[0])
    luid = 101
    for i in range(n_msgs):
        m = mid[i]
        if i and i % snap_every == 0:
            snaps += snap(ts[i] - 1, luid, m + (3 if i % (2 * snap_every) == 0 else 0))
            luid += 1
        b = bool(rng.random() < 0.5)
        rows.append((int(ts[i]), int(ts[i]) + 7, "bid" if b else "ask", round(((m - 1) if b else m) * 0.1, 1),
                     float(rng.uniform(0.2, 3)), luid))
        for _ in range(int(rng.integers(1, 12))):
            off = int(rng.integers(1, 60))
            p = (m - 1 - off) if b else (m + off)
            q = 0.0 if rng.random() < 0.25 else float(rng.uniform(0.01, 3))
            rows.append((int(ts[i]), int(ts[i]) + 7, "bid" if b else "ask", round(p * 0.1, 1), q, luid))
        luid += 1
    depth = pl.DataFrame(rows, schema=["ts", "timestamp_ms", "side", "price", "quantity", "last_update_id"], orient="row")
    nt = n_msgs
    tt = np.sort(rng.integers(1_000, int(ts[-1]), nt))
    idx = np.searchsorted(ts, tt).clip(0, n_msgs - 1)
    sell = rng.random(nt) < 0.5
    tp = np.where(sell, mid[idx] - 1 - (rng.random(nt) < 0.1) * 3, mid[idx] + (rng.random(nt) < 0.02) * 20)
    wrong = rng.random(nt) < 0.003                      # a few "impossible" trades -> stale-book flags
    tp = np.round(np.where(wrong & sell, mid[idx] + 8, tp) * 0.1, 1)
    trades = pl.DataFrame({"ts": tt, "price": tp, "quantity": rng.exponential(0.5, nt), "buyer_maker": sell})
    return pl.DataFrame(snaps), depth, trades, int(ts[-1])


def run(cls, simcls, snaps, depth, trades, start, end, sample_ms, max_depth, chunks=3):
    r = cls(snaps, start, end, max_depth=max_depth, sample_ms=sample_ms)
    sim = None
    if simcls is not None:
        sim = simcls(trades, start, end - 10_000, 500, 10_000)
        if cls is FastReplayer:
            r.sim = sim
        else:
            r.hook = sim
    edges = np.linspace(depth["ts"].min(), depth["ts"].max() + 1, chunks + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        r.feed(depth.filter((pl.col("ts") >= a) & (pl.col("ts") < b)))
    ev, st = r.finish()
    return ev, st, (sim.finish() if sim is not None else None), sim


@pytest.mark.parametrize("sample_ms,max_depth,start", [(0, 1000, 0), (100, 30, 0), (100, 1000, 20_000)])
def test_fast_book_matches_python(sample_ms, max_depth, start):
    snaps, depth, trades, end = market()
    ev_py, st_py, _, _ = run(Replayer, None, snaps, depth, trades, start, end, sample_ms, max_depth)
    ev_fa, st_fa, _, _ = run(FastReplayer, None, snaps, depth, trades, start, end, sample_ms, max_depth)
    assert ev_py.height > 100
    assert ev_fa.equals(ev_py)
    for f in ("messages", "warmup_messages", "levels_pruned", "uncross_removed", "crossed_unresolved",
              "gaps_over_1s", "resyncs", "time_gaps"):
        assert getattr(st_fa, f) == getattr(st_py, f), f
    assert len(st_fa.snapshot_checks) == len(st_py.snapshot_checks) > 0
    for a, b in zip(st_fa.snapshot_checks, st_py.snapshot_checks):
        assert a == b


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_fast_queue_sim_matches_python(seed):
    snaps, depth, trades, end = market(seed=seed)
    _, _, o_py, s_py = run(Replayer, QueueSim, snaps, depth, trades, 0, end, 100, 1000)
    _, _, o_fa, s_fa = run(FastReplayer, FastQueueSim, snaps, depth, trades, 0, end, 100, 1000)
    assert o_py.height > 50 and o_py["fill_ms_pess"].is_not_null().sum() > 10
    assert o_fa.select(o_py.columns).equals(o_py)
    assert len(s_py.bad_trades) > 0
    assert s_fa.bad_trades == s_py.bad_trades and s_fa.resyncs == s_py.resyncs
    assert not o_py["valid"].all() and o_py["valid"].any()


def test_fast_day_commands_match_python(tmp_path, monkeypatch):
    """The fast process_day / simulate_day write the same tables as the originals, from raw files on disk."""
    from datetime import date
    import src.data.process_day as pdm
    import src.fast.process_day as fpd
    import src.fast.simulator as fsim
    import src.fills.simulator as psim
    from src.config import table_dir

    day = date(2025, 11, 1)
    t_day = pdm.day_ms(day) + 600_000
    snaps, depth, trades, _ = market(n_msgs=6_000, seed=7)
    root = tmp_path / "raw"
    sh = lambda c: pl.col(c) + t_day
    raw = {
        "snapshots": snaps.with_columns(sh("timestamp_ms")),
        "depth": depth.with_columns(sh("ts").alias("exchange_ts"), sh("timestamp_ms")).drop("ts"),
        "trades": trades.with_columns(sh("ts").alias("exchange_ts"), sh("ts").alias("timestamp_ms")).drop("ts"),
    }
    for name, df in raw.items():
        d = table_dir(name, root=root)
        d.mkdir(parents=True, exist_ok=True)
        df.write_parquet(d / f"{day}.parquet")
    for m in (pdm, fpd, psim, fsim):
        monkeypatch.setattr(m, "raw_root", lambda source: root)
    monkeypatch.setattr(pdm, "PROCESSED_DIR", tmp_path / "processed")

    ev_py, st_py = pdm.process_day(day, "tardis")
    ev_fa, st_fa = fpd.process_day(day, "tardis", out_dir=tmp_path / "processed_fast")
    assert ev_py.height > 1000 and ev_py.equals(ev_fa)
    assert st_py.messages == st_fa.messages and len(st_py.snapshot_checks) == len(st_fa.snapshot_checks)

    o_py = psim.simulate_day(day, "tardis", verbose=False)
    o_fa = fsim.simulate_day(day, "tardis", verbose=False)
    assert o_py.height > 100 and o_py.equals(o_fa)


def test_queue_positions_back_equals_default_and_front_fills_first():
    """--fracs: the frac = 1 orders are exactly the default orders; a smaller share ahead never fills later."""
    snaps, depth, trades, end = market(seed=4)
    _, _, o_def, _ = run(FastReplayer, FastQueueSim, snaps, depth, trades, 0, end, 100, 1000)

    class Pos(FastQueueSim):
        def __init__(self, *a, **k):
            super().__init__(*a, fracs=(0.0, 0.25, 1.0), **k)

    _, _, o_pos, _ = run(FastReplayer, Pos, snaps, depth, trades, 0, end, 100, 1000)
    assert o_pos.height == 3 * o_def.height
    back = o_pos.filter(pl.col("frac") == 1.0).drop("oid", "frac")
    assert back.equals(o_def.drop("oid"))
    for r in ("pess", "mix", "opt"):
        f = {fr: o_pos.filter(pl.col("frac") == fr)[f"fill_ms_{r}"].fill_null(10**9).to_numpy() for fr in (0.0, 0.25, 1.0)}
        assert (f[0.0] <= f[0.25]).all() and (f[0.25] <= f[1.0]).all()
        assert (f[0.0] < f[1.0]).any()
